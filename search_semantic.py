"""Search saved E5 embeddings and return distinct source documents."""

import argparse
import json

import numpy as np

from build_embeddings import (
    CHUNKS_PATH, EMBEDDING_DIMENSION, MAX_TOKENS, MODEL_NAME,
    MODEL_REVISION, OUTPUT_DIR, PASSAGE_PREFIX, load_model, sha256_file,
)

QUERY_PREFIX = "query: "


def rank_documents(scores, chunks, top_k=5):
    """Keep the highest-scoring fragment of each original document."""
    if top_k < 1:
        raise ValueError("top_k должен быть положительным.")
    seen_documents = set()
    results = []
    for index in np.argsort(-np.asarray(scores), kind="stable"):
        chunk = chunks[index]
        document_id = chunk["document_id"]
        if document_id in seen_documents:
            continue
        seen_documents.add(document_id)
        results.append({"score": float(scores[index]), "document": chunk})
        if len(results) == top_k:
            break
    return results


class SemanticSearch:
    def __init__(self, embeddings_dir=OUTPUT_DIR, chunks_path=CHUNKS_PATH, model=None):
        self.manifest = json.loads(
            (embeddings_dir / "manifest.json").read_text(encoding="utf-8")
        )
        expected_settings = {
            "model_name": MODEL_NAME,
            "model_revision": MODEL_REVISION,
            "passage_prefix": PASSAGE_PREFIX,
            "query_prefix": QUERY_PREFIX,
            "max_tokens": MAX_TOKENS,
            "normalize_embeddings": True,
            "dtype": "float32",
        }
        for key, value in expected_settings.items():
            if self.manifest.get(key) != value:
                raise ValueError(f"Параметр индекса {key} не соответствует поиску.")

        paths_and_checksums = [
            (chunks_path, "source_sha256"),
            (embeddings_dir / "embeddings.npy", "embeddings_sha256"),
            (embeddings_dir / "chunk_ids.json", "chunk_ids_sha256"),
        ]
        for path, key in paths_and_checksums:
            if sha256_file(path) != self.manifest.get(key):
                raise ValueError(f"Контрольная сумма не совпадает: {path.name}.")

        chunk_ids = json.loads(
            (embeddings_dir / "chunk_ids.json").read_text(encoding="utf-8")
        )
        with chunks_path.open(encoding="utf-8") as file:
            self.chunks = [json.loads(line) for line in file if line.strip()]
        if not chunk_ids or len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Список ID пуст или содержит повторы.")
        if chunk_ids != [chunk["chunk_id"] for chunk in self.chunks]:
            raise ValueError("Порядок ID не соответствует фрагментам корпуса.")

        self.embeddings = np.load(
            embeddings_dir / "embeddings.npy", allow_pickle=False, mmap_mode="r",
        )
        expected_shape = (len(self.chunks), EMBEDDING_DIMENSION)
        if self.embeddings.shape != expected_shape:
            raise ValueError("Размер матрицы не соответствует фрагментам.")
        if list(expected_shape) != self.manifest.get("shape"):
            raise ValueError("Размер матрицы не соответствует манифесту.")
        if self.embeddings.dtype != np.float32 or not np.isfinite(self.embeddings).all():
            raise ValueError("Матрица должна содержать конечные числа float32.")
        norms = np.linalg.norm(self.embeddings, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-5):
            raise ValueError("Сохранённые векторы не нормализованы.")
        self.model = model

    def search(self, query, top_k=5):
        if top_k < 1:
            raise ValueError("top_k должен быть положительным.")
        if not query.strip():
            return []
        if self.model is None:
            self.model = load_model()

        query_text = QUERY_PREFIX + query.strip()
        token_ids = self.model.tokenizer.encode(
            query_text, add_special_tokens=True, truncation=False, verbose=False,
        )
        if len(token_ids) > MAX_TOKENS:
            raise ValueError("Запрос длиннее 512 токенов. Сократите описание.")

        query_embedding = self.model.encode(
            [query_text], normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False, prompt="",
        )
        query_embedding = np.asarray(query_embedding, dtype=np.float32)
        if query_embedding.shape != (1, EMBEDDING_DIMENSION):
            raise ValueError("Неверная размерность вектора запроса.")
        if not np.isfinite(query_embedding).all() or not np.allclose(
            np.linalg.norm(query_embedding, axis=1), 1.0, atol=1e-5,
        ):
            raise ValueError("Вектор запроса должен быть конечным и нормализованным.")

        # For normalized vectors, dot product equals cosine similarity.
        scores = self.embeddings @ query_embedding[0]
        return rank_documents(scores, self.chunks, top_k)


def main():
    parser = argparse.ArgumentParser(description="Семантический поиск по ATT&CK")
    parser.add_argument("query", nargs="?", help="Вопрос на русском или английском")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    query = args.query if args.query is not None else input("Поисковый запрос: ")
    try:
        searcher = SemanticSearch()
        results = searcher.search(query, top_k=args.top_k)
    except (ValueError, OSError) as error:
        parser.exit(status=2, message=f"Ошибка: {error}\n")

    if not results:
        print("Запрос пуст.")
    for position, result in enumerate(results, start=1):
        chunk = result["document"]
        print(f"\nРезультат {position}")
        print("Косинусное сходство:", round(result["score"], 4))
        print("ID документа:", chunk["document_id"])
        print("ID фрагмента:", chunk["chunk_id"])
        print(chunk["text"])
        urls = list(dict.fromkeys(
            reference["url"] for reference in chunk.get("references", [])
            if reference.get("url")
        ))
        if urls:
            print("Источники:")
            for url in urls:
                print(url)


if __name__ == "__main__":
    main()
