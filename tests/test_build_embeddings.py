import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from build_embeddings import (
    EMBEDDING_DIMENSION, MAX_TOKENS, encode_texts, save_embeddings, sha256_file,
)


class RecordingModel:
    max_seq_length = MAX_TOKENS

    def __init__(self, too_long_at=None):
        self.too_long_at = too_long_at
        self.checked = 0
        self.encode_called = False

    def tokenizer(self, texts, **kwargs):
        ids = []
        for _ in texts:
            count = MAX_TOKENS + 1 if self.checked == self.too_long_at else 3
            ids.append([0] * count)
            self.checked += 1
        return {"input_ids": ids}

    def encode(self, texts, **kwargs):
        self.encode_called = True
        vectors = np.zeros((len(texts), EMBEDDING_DIMENSION), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors


class BuildEmbeddingsTests(unittest.TestCase):
    def test_long_input_in_later_validation_batch_fails_before_encoding(self):
        model = RecordingModel(too_long_at=270)
        with self.assertRaisesRegex(ValueError, "Текст 270"):
            encode_texts(["text"] * 300, model)
        self.assertFalse(model.encode_called)

    def test_saved_ids_and_manifest_match_matrix_rows(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            vectors = np.zeros((2, EMBEDDING_DIMENSION), dtype=np.float32)
            vectors[0, 0] = 1.0
            vectors[1, 1] = 1.0
            ids = ["second-in-source", "first-alphabetically"]
            save_embeddings(vectors, ids, "source-hash", output)

            self.assertEqual(json.loads((output / "chunk_ids.json").read_text()), ids)
            np.testing.assert_array_equal(
                np.load(output / "embeddings.npy", allow_pickle=False), vectors,
            )
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["source_sha256"], "source-hash")
            self.assertEqual(manifest["shape"], [2, EMBEDDING_DIMENSION])
            self.assertEqual(manifest["embeddings_sha256"], sha256_file(output / "embeddings.npy"))
            self.assertEqual(manifest["chunk_ids_sha256"], sha256_file(output / "chunk_ids.json"))

    def test_wrong_row_count_does_not_replace_existing_files(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            existing = output / "manifest.json"
            existing.write_text("previous result")
            with self.assertRaises(ValueError):
                save_embeddings(np.zeros((2, EMBEDDING_DIMENSION)), ["one"], "hash", output)
            self.assertEqual(existing.read_text(), "previous result")
            self.assertFalse((output / "embeddings.npy").exists())


if __name__ == "__main__":
    unittest.main()
