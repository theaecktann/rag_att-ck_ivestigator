import unittest

from build_context import build_context_with_sources, format_chunk
from search_hybrid import HybridSearch, fuse_rankings


def hit(document_id, score=1.0, fragment=0):
    return {"score": score, "document": {
        "document_id": document_id,
        "chunk_id": f"{document_id}:{fragment}",
        "text": f"Example {document_id}",
    }}


class FakeSemantic:
    chunks = [hit("a")["document"], hit("b")["document"]]

    def __init__(self):
        self.queries = []

    def search(self, query, top_k=5):
        self.queries.append((query, top_k))
        return [hit("b", 0.9), hit("a", 0.8)][:top_k]


class HybridSearchTests(unittest.TestCase):
    def test_exact_id_returns_technique_cards_in_query_order(self):
        semantic = FakeSemantic()
        parent = hit("parent")["document"]
        domain = hit("domain")["document"]
        local = hit("local")["document"]
        for chunk, attack_id in zip((parent, domain, local), ("T1078", "T1078.002", "T1078.003")):
            chunk.update(document_kind="technique", attack_id=attack_id)
        procedure = hit("procedure")["document"]
        procedure.update(document_kind="procedure", technique_attack_id="T1078.003")
        semantic.chunks = [*semantic.chunks, parent, domain, local, procedure]
        searcher = HybridSearch(semantic=semantic, rerank=False)

        results = searcher.search("Сравни t1078.003, T1078.002 и T1078.003.", top_k=3)
        self.assertEqual([result["document"] for result in results[:2]], [local, domain])
        self.assertTrue(all(result["exact_match"] for result in results[:2]))
        self.assertTrue(results[2]["ranks"])
        self.assertEqual(searcher.exact_search("XT1078 T1078.0030 T1078.03 T9999"), [])
        self.assertEqual(searcher.exact_search("Что такое T1078?"), [{"document": parent}])

    def test_exact_cards_fit_before_secondary_fragments(self):
        first = hit("first")["document"]
        second = hit("second")["document"]
        supplemental = hit("first", fragment=1)["document"]
        results = fuse_rankings({
            "semantic": [{"document": supplemental, "score": 1.0}],
            "exact": [{"document": first}, {"document": second}],
        })
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["ranks"], {"semantic": 1})
        self.assertEqual(results[0]["matched_chunks"], [first, supplemental])

        budget = len(format_chunk(first, 1)) + len(format_chunk(second, 2)) + 2
        _, sources = build_context_with_sources(results, max_chars=budget)
        self.assertEqual(sources, [first, second])

    def test_shared_document_gets_votes_without_combining_raw_scores(self):
        results = fuse_rankings({
            "bm25": [hit("a", 1000000), hit("shared", 1)],
            "semantic": [hit("b", 0.99), hit("shared", 0.8)],
        })
        self.assertEqual(results[0]["document"]["document_id"], "shared")
        self.assertAlmostEqual(results[0]["score"], 2 / 62)
        self.assertEqual(results[0]["ranks"], {"bm25": 2, "semantic": 2})

    def test_repeated_fragments_do_not_receive_extra_votes(self):
        results = fuse_rankings({"bm25": [hit("a"), hit("a", fragment=1), hit("b")]})
        self.assertEqual(len(results), 2)
        self.assertAlmostEqual(results[0]["score"], 1 / 61)
        self.assertAlmostEqual(results[1]["score"], 1 / 62)

    def test_different_fragments_are_kept_as_evidence_for_one_document(self):
        results = fuse_rankings({
            "bm25": [hit("a", fragment=0)],
            "semantic": [hit("a", fragment=1)],
        })
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["document"]["chunk_id"], "a:1")
        self.assertEqual([c["chunk_id"] for c in results[0]["matched_chunks"]], ["a:0", "a:1"])

    def test_russian_query_uses_semantic_ranking_when_bm25_has_no_tokens(self):
        semantic = FakeSemantic()
        searcher = HybridSearch(semantic=semantic, candidate_pool=10, rerank=False)
        results = searcher.search("Пароли браузеров", top_k=2)
        self.assertEqual([r["document"]["document_id"] for r in results], ["b", "a"])
        self.assertTrue(all(set(r["ranks"]) == {"semantic"} for r in results))
        self.assertEqual(semantic.queries, [("Пароли браузеров", 10)])

    def test_blank_query_does_not_call_semantic_model(self):
        semantic = FakeSemantic()
        searcher = HybridSearch(semantic=semantic)
        self.assertEqual(searcher.search("  "), [])
        self.assertEqual(semantic.queries, [])

    def test_candidate_pool_expands_to_requested_top_k(self):
        semantic = FakeSemantic()
        searcher = HybridSearch(semantic=semantic, candidate_pool=1, rerank=False)
        searcher.search("Пароли", top_k=3)
        self.assertEqual(semantic.queries, [("Пароли", 3)])

    def test_invalid_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            fuse_rankings({}, rank_constant=0)
        with self.assertRaises(ValueError):
            HybridSearch(semantic=FakeSemantic(), candidate_pool=0)


if __name__ == "__main__":
    unittest.main()
