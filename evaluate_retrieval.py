import json
from pathlib import Path

from build_embeddings import sha256_file
from search_bm25 import search as search_bm25
from search_hybrid import HybridSearch, fuse_rankings

PROJECT_DIR = Path(__file__).resolve().parent
CASES_PATH = PROJECT_DIR / "tests/bm25_cases.jsonl"
REPORT_PATH = PROJECT_DIR / "data/evaluation/retrieval_comparison.json"


def describe_results(results, expected_ids):
    rank = next((
        index for index, result in enumerate(results, start=1)
        if result["document"]["document_id"] in expected_ids
    ), None)
    return {
        "expected_rank": rank,
        "hit_at_5": rank is not None,
        "results": [
            {
                "document_id": result["document"]["document_id"],
                "chunk_id": result["document"].get("chunk_id"),
                "score": result["score"],
                **({
                    "ranks": result["ranks"],
                    "exact_match": result.get("exact_match", False),
                    "retriever_scores": result["retriever_scores"],
                    "matched_chunk_ids": [c["chunk_id"] for c in result["matched_chunks"]],
                } if "ranks" in result else {}),
            }
            for result in results
        ],
    }


def main():
    with CASES_PATH.open(encoding="utf-8") as file:
        cases = [json.loads(line) for line in file if line.strip()]
    if not cases:
        raise ValueError("Нет проверочных вопросов.")

    hybrid = HybridSearch(rerank=False)
    semantic = hybrid.semantic
    document_ids = {chunk["document_id"] for chunk in semantic.chunks}
    for case in cases:
        expected = set(case["expected_document_ids"])
        if not expected or not expected <= document_ids:
            raise ValueError(f"{case['id']}: ожидаемый источник отсутствует в корпусе.")

    methods = ["bm25_documents", "bm25_chunks", "semantic_chunks", "hybrid_chunks"]
    rows = []
    print("Вопрос | BM25 документы | BM25 фрагменты | Семантический | Гибридный", flush=True)
    for case in cases:
        query = case["query"]
        candidates = hybrid.retrieve_candidates(query, top_k=5)
        results = {
            "bm25_documents": search_bm25(query, top_k=5),
            "bm25_chunks": candidates["bm25"][:5],
            "semantic_chunks": candidates["semantic"][:5],
            "hybrid_chunks": fuse_rankings(candidates, top_k=5,
                                            rank_constant=hybrid.rank_constant),
        }
        row = {**case, "methods": {
            name: describe_results(results[name], set(case["expected_document_ids"]))
            for name in methods
        }}
        rows.append(row)
        print(case["id"], "|", " | ".join(
            str(row["methods"][name]["expected_rank"] or "нет") for name in methods
        ), flush=True)

    summary = {}
    for name in methods:
        ranks = [row["methods"][name]["expected_rank"] for row in rows]
        summary[name] = {
            "questions": len(rows),
            "hits_at_5": sum(rank is not None for rank in ranks),
            "hit_at_1": sum(rank == 1 for rank in ranks) / len(rows),
            "hit_at_5": sum(rank is not None for rank in ranks) / len(rows),
            "mrr_at_5": sum(1 / rank for rank in ranks if rank is not None) / len(rows),
        }
    report = {
        "model_name": semantic.manifest["model_name"],
        "model_revision": semantic.manifest["model_revision"],
        "source_sha256": semantic.manifest["source_sha256"],
        "cases_sha256": sha256_file(CASES_PATH),
        "top_k": 5,
        "document_aggregation": "maximum fragment score per document_id",
        "hybrid": {
            "fusion": "reciprocal_rank_fusion",
            "exact_technique_id_priority": True,
            "rank_constant": hybrid.rank_constant,
            "candidate_pool": hybrid.candidate_pool,
            "weights": "equal",
            "fusion_unit": "document_id",
        },
        "label_note": "Проверяется нахождение известных источников, а не полнота всех релевантных записей.",
        "summary": summary,
        "cases": rows,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Сохранено:", REPORT_PATH)


if __name__ == "__main__":
    main()
