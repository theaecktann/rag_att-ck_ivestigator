"""Prioritize exact ATT&CK techniques, then rank other results with RRF."""

import argparse
import re

from rank_bm25 import BM25Okapi

from reranker import Reranker
from search_semantic import SemanticSearch, rank_documents

CANDIDATE_POOL = 50
RERANK_POOL = 20
RRF_RANK_CONSTANT = 60
TECHNIQUE_ID = re.compile(r"\bT[0-9]{4}(?:\.[0-9]{3})?\b(?!\.[0-9])", re.IGNORECASE)


def tokenize(text):
    # Same tokenization as the original BM25 baseline, without importing its index.
    return re.findall(r"[a-z0-9]+", text.lower())


def fuse_rankings(rankings, top_k=5, rank_constant=RRF_RANK_CONSTANT):
    """Put exact matches first and fuse scored rankings by document ID."""
    if top_k < 1 or rank_constant < 1:
        raise ValueError("top_k и rank_constant должны быть положительными.")
    combined = {}
    for method, results in rankings.items():
        if method == "exact":
            continue
        seen = set()
        rank = 0
        for result in results:
            chunk = result["document"]
            document_id = chunk["document_id"]
            if document_id in seen:
                continue
            seen.add(document_id)
            rank += 1
            if document_id not in combined:
                combined[document_id] = {
                    "score": 0.0,
                    "document": chunk,
                    "ranks": {},
                    "retriever_scores": {},
                    "matched_chunks": [],
                }
            entry = combined[document_id]
            entry["score"] += 1.0 / (rank_constant + rank)
            entry["ranks"][method] = rank
            entry["retriever_scores"][method] = result["score"]
            if chunk["chunk_id"] not in {c["chunk_id"] for c in entry["matched_chunks"]}:
                entry["matched_chunks"].append(chunk)
            # Keep both fragments as evidence; use the semantic one as the preview.
            if method == "semantic":
                entry["document"] = chunk

    exact_results = []
    for result in rankings.get("exact", []):
        chunk = result["document"]
        entry = combined.pop(chunk["document_id"], {
            "score": 0.0,
            "ranks": {},
            "retriever_scores": {},
            "matched_chunks": [],
        })
        entry["document"] = chunk
        entry["exact_match"] = True
        entry["matched_chunks"] = [chunk] + [
            matched for matched in entry["matched_chunks"]
            if matched["chunk_id"] != chunk["chunk_id"]
        ]
        exact_results.append(entry)

    ranked = sorted(combined.values(), key=lambda entry: (
        -entry["score"],
        min(entry["ranks"].values()),
        entry["document"]["document_id"],
    ))
    return (exact_results + ranked)[:top_k]


class HybridSearch:
    def __init__(self, semantic=None, candidate_pool=CANDIDATE_POOL,
                 rank_constant=RRF_RANK_CONSTANT, *, rerank=True):
        if candidate_pool < 1 or rank_constant < 1:
            raise ValueError("candidate_pool и rank_constant должны быть положительными.")
        self.semantic = semantic if semantic is not None else SemanticSearch()
        self.candidate_pool = candidate_pool
        self.rank_constant = rank_constant
        self.reranker = Reranker() if rerank else None
        self.bm25 = BM25Okapi([
            tokenize(chunk["text"]) for chunk in self.semantic.chunks
        ])
        self.techniques_by_attack_id = {
            chunk["attack_id"]: chunk for chunk in self.semantic.chunks
            if chunk.get("document_kind") == "technique"
            and chunk.get("attack_id") and chunk.get("chunk_index", 0) == 0
        }

    def exact_search(self, query):
        attack_ids = dict.fromkeys(match.group().upper() for match in TECHNIQUE_ID.finditer(query))
        return [
            {"document": self.techniques_by_attack_id[attack_id]}
            for attack_id in attack_ids if attack_id in self.techniques_by_attack_id
        ]

    def lexical_search(self, query, top_k, *, bm25_expansion=None):
        if top_k < 1:
            raise ValueError("top_k должен быть положительным.")
        tokens = tokenize(query)
        if bm25_expansion:
            original_tokens = set(tokens)
            tokens.extend(token for token in dict.fromkeys(tokenize(bm25_expansion))
                          if token not in original_tokens)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked = rank_documents(scores, self.semantic.chunks, top_k)
        return [result for result in ranked if result["score"] > 0]

    def retrieve_candidates(self, query, top_k=5, *, bm25_expansion=None):
        if top_k < 1:
            raise ValueError("top_k должен быть положительным.")
        if not query.strip():
            return {"bm25": [], "semantic": [], "exact": []}
        pool_size = max(self.candidate_pool, top_k)
        return {
            "bm25": self.lexical_search(query, pool_size, bm25_expansion=bm25_expansion),
            "semantic": self.semantic.search(query, top_k=pool_size),
            "exact": self.exact_search(query),
        }

    def search(self, query, top_k=5, *, bm25_expansion=None):
        if top_k < 1:
            raise ValueError("top_k должен быть положительным.")
        pool_size = max(top_k, RERANK_POOL) if self.reranker is not None else top_k
        candidates = self.retrieve_candidates(query, pool_size, bm25_expansion=bm25_expansion)
        results = fuse_rankings(candidates, pool_size, self.rank_constant)
        if self.reranker is not None:
            results = self.reranker.rerank(query, results)
        return results[:top_k]


def main():
    parser = argparse.ArgumentParser(description="Гибридный поиск BM25 + E5 по ATT&CK")
    parser.add_argument("query", nargs="?")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-pool", type=int, default=CANDIDATE_POOL)
    parser.add_argument("--rank-constant", type=int, default=RRF_RANK_CONSTANT)
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=True,
                        help="Переранжировать кандидатов с MiniLM (включено по умолчанию)")
    args = parser.parse_args()
    query = args.query if args.query is not None else input("Поисковый запрос: ")
    try:
        searcher = HybridSearch(candidate_pool=args.candidate_pool,
                                rank_constant=args.rank_constant, rerank=args.rerank)
        results = searcher.search(query, args.top_k)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(status=2, message=f"Ошибка: {error}\n")

    if not results:
        print("Запрос пуст.")
    for position, result in enumerate(results, start=1):
        print(f"\nРезультат {position}")
        if result.get("exact_match"):
            print("Точное совпадение ATT&CK ID:", result["document"]["attack_id"])
        if result["ranks"]:
            print("Оценка RRF:", round(result["score"], 6))
            print("Места в исходных выдачах:", result["ranks"])
        if "reranker_score" in result:
            print("Оценка реранкера:", round(result["reranker_score"], 6))
        print("ID документа:", result["document"]["document_id"])
        for chunk in result["matched_chunks"]:
            print("\nФрагмент:", chunk["chunk_id"])
            print(chunk["text"])
        urls = list(dict.fromkeys(
            reference["url"]
            for chunk in result["matched_chunks"]
            for reference in chunk.get("references", [])
            if reference.get("url")
        ))
        if urls:
            print("Источники:")
            for url in urls:
                print(url)


if __name__ == "__main__":
    main()
