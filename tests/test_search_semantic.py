import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from build_embeddings import EMBEDDING_DIMENSION, save_embeddings, sha256_file
from search_semantic import SemanticSearch, rank_documents


class FakeTokenizer:
    def encode(self, text, **kwargs):
        return list(range(len(text)))


class FakeModel:
    tokenizer = FakeTokenizer()

    def encode(self, texts, **kwargs):
        self.texts = texts
        result = np.zeros((1, EMBEDDING_DIMENSION), dtype=np.float32)
        result[0, 0] = 1
        return result


class SemanticSearchTests(unittest.TestCase):
    def make_index(self, root):
        chunks_path = root / "chunks.jsonl"
        chunks = [
            {"chunk_id": "a:0", "document_id": "a", "text": "First part"},
            {"chunk_id": "a:1", "document_id": "a", "text": "Second part"},
            {"chunk_id": "b:0", "document_id": "b", "text": "Other document"},
        ]
        chunks_path.write_text("".join(json.dumps(c) + "\n" for c in chunks))
        vectors = np.zeros((3, EMBEDDING_DIMENSION), dtype=np.float32)
        vectors[0, 0] = 1
        vectors[1, 0:2] = [0.8, 0.6]
        vectors[2, 1] = 1
        save_embeddings(vectors, [c["chunk_id"] for c in chunks], sha256_file(chunks_path), root)
        return chunks_path, chunks

    def test_distinct_documents_keep_their_best_fragment(self):
        chunks = [{"document_id": "a"}, {"document_id": "a"}, {"document_id": "b"}]
        results = rank_documents(np.array([0.4, 0.9, 0.7]), chunks, top_k=2)
        self.assertEqual([r["document"]["document_id"] for r in results], ["a", "b"])
        self.assertEqual(results[0]["score"], 0.9)

    def test_russian_query_keeps_text_and_gets_query_prefix(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path, _ = self.make_index(root)
            model = FakeModel()
            searcher = SemanticSearch(root, path, model=model)
            results = searcher.search("  Пароли из браузера  ", top_k=2)
            self.assertEqual(model.texts, ["query: Пароли из браузера"])
            self.assertEqual([r["document"]["document_id"] for r in results], ["a", "b"])
            self.assertAlmostEqual(results[0]["score"], 1.0)

    def test_modified_corpus_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path, _ = self.make_index(root)
            path.write_text(path.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "Контрольная сумма"):
                SemanticSearch(root, path)

    def test_reordered_ids_are_rejected_even_with_updated_checksum(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path, _ = self.make_index(root)
            ids_path = root / "chunk_ids.json"
            ids_path.write_text(json.dumps(["a:1", "a:0", "b:0"]))
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["chunk_ids_sha256"] = sha256_file(ids_path)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Порядок ID"):
                SemanticSearch(root, path)

    def test_blank_query_does_not_load_model_and_long_query_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path, _ = self.make_index(root)
            searcher = SemanticSearch(root, path)
            self.assertEqual(searcher.search("  "), [])
            self.assertIsNone(searcher.model)
            searcher.model = FakeModel()
            with self.assertRaisesRegex(ValueError, "512"):
                searcher.search("x" * 513)


if __name__ == "__main__":
    unittest.main()
