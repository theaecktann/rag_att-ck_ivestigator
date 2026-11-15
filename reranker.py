"""Rerank hybrid search results with a multilingual cross-encoder."""

from math import isfinite

from build_embeddings import MODEL_CACHE

MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class Reranker:
    def __init__(self):
        self.model = None

    def rerank(self, query, results):
        """Keep exact matches first and sort other documents by their best chunk."""
        exact = [result for result in results if result.get("exact_match")]
        candidates = [result for result in results if not result.get("exact_match")]
        if not candidates:
            return exact

        chunks_by_result = [result["matched_chunks"] or [result["document"]]
                            for result in candidates]
        pairs = [(query, chunk["text"]) for chunks in chunks_by_result for chunk in chunks]

        if self.model is None:
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(
                MODEL_NAME, device="cpu", max_length=512, cache_folder=str(MODEL_CACHE),
                model_kwargs={"use_safetensors": True},
            )
        scores = self.model.predict(pairs, batch_size=8, show_progress_bar=False)
        scores = [float(score) for score in scores]
        if len(scores) != len(pairs) or not all(isfinite(score) for score in scores):
            raise ValueError("Реранкер вернул некорректные оценки.")

        ranked = []
        offset = 0
        for result, chunks in zip(candidates, chunks_by_result, strict=True):
            end = offset + len(chunks)
            ranked_chunks = sorted(zip(scores[offset:end], chunks, strict=True),
                                   key=lambda pair: pair[0], reverse=True)
            best_score, best_chunk = ranked_chunks[0]
            ranked.append({
                **result,
                "document": best_chunk,
                "matched_chunks": [chunk for _, chunk in ranked_chunks],
                "reranker_score": best_score,
            })
            offset = end

        return exact + sorted(ranked, key=lambda result: result["reranker_score"], reverse=True)
