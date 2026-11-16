import unittest

from build_chunks import PASSAGE_PREFIX, chunk_document


class CharacterTokenizer:
    """One character per token, plus two special tokens, for boundary tests."""

    def encode(self, text, **kwargs):
        return [0] * (len(text) + 2)


class ChunkDocumentTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer()

    def document(self, description, header="Technique: Example\n\n"):
        return {
            "document_id": "attack-pattern--example",
            "document_kind": "technique",
            "description": description,
            "description_raw": "original source",
            "text": header + description,
            "references": [{"source_name": "Report", "url": "https://example.com"}],
        }

    def test_short_document_is_unchanged_and_prefix_is_counted(self):
        document = self.document("Small description.")
        chunks = chunk_document(document, self.tokenizer, 80)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], document["text"])
        self.assertEqual(chunks[0]["token_count"], len(PASSAGE_PREFIX + document["text"]) + 2)
        self.assertEqual(chunks[0]["references"], document["references"])

    def test_prefers_paragraphs_and_restores_source_exactly(self):
        body = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        document = self.document(body)
        chunks = chunk_document(document, self.tokenizer, 65)
        self.assertEqual([c["description"] for c in chunks], [
            "First paragraph.\n\n", "Second paragraph.\n\n", "Third paragraph."
        ])
        self.assertEqual("".join(c["description"] for c in chunks), body)
        for chunk in chunks:
            self.assertEqual(chunk["description"], body[chunk["char_start"]:chunk["char_end"]])
            self.assertLessEqual(chunk["token_count"], 65)

    def test_long_unbroken_unicode_text_is_lossless(self):
        document = self.document("я🙂" * 100)
        chunks = chunk_document(document, self.tokenizer, 64)
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(c["description"] for c in chunks), document["description"])
        self.assertEqual(len({c["chunk_id"] for c in chunks}), len(chunks))
        self.assertTrue(all(c["text"].startswith("Technique: Example\n\n") for c in chunks))
        self.assertTrue(all(c["token_count"] <= 64 for c in chunks))

    def test_too_large_header_raises_instead_of_truncating(self):
        with self.assertRaises(ValueError):
            chunk_document(self.document("body", header="H" * 100), self.tokenizer, 64)

    def test_inconsistent_source_raises(self):
        document = self.document("body")
        document["text"] = "different text"
        with self.assertRaises(ValueError):
            chunk_document(document, self.tokenizer)


if __name__ == "__main__":
    unittest.main()
