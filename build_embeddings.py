import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
CHUNKS_PATH = PROJECT_DIR / "data/processed/chunks.jsonl"
PASSAGE_PREFIX = "passage: "
MODEL_NAME = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_CACHE = PROJECT_DIR / "data/model_cache"
MAX_TOKENS = 512
EMBEDDING_DIMENSION = 384
BATCH_SIZE = 32
OUTPUT_DIR = PROJECT_DIR / "data/embeddings"


def load_chunks(path):
    chunk_ids = []
    texts = []
    seen_ids = set()

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            chunk = json.loads(line)
            chunk_id = chunk.get("chunk_id")
            text = chunk.get("text")

            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(f"Строка {line_number}: нет корректного chunk_id.")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Строка {line_number}: нет непустого текста.")
            if chunk_id in seen_ids:
                raise ValueError(f"Строка {line_number}: повторяется ID {chunk_id}.")
            if chunk.get("embedding_model") != MODEL_NAME:
                raise ValueError(f"Строка {line_number}: фрагмент для другой модели.")
            if chunk.get("embedding_prefix") != PASSAGE_PREFIX:
                raise ValueError(f"Строка {line_number}: другой префикс модели.")

            seen_ids.add(chunk_id)
            chunk_ids.append(chunk_id)
            texts.append(PASSAGE_PREFIX + text)

    if not chunk_ids:
        raise ValueError("Файл фрагментов пуст.")

    return chunk_ids, texts


def load_model():
    import torch
    from sentence_transformers import SentenceTransformer

    # Avoid using all CPU threads on the user's computer during indexing.
    torch.set_num_threads(4)
    model = SentenceTransformer(
        MODEL_NAME,
        revision=MODEL_REVISION,
        cache_folder=str(MODEL_CACHE),
        device="cpu",
        local_files_only=True,
    )
    model.max_seq_length = MAX_TOKENS
    return model


def encode_texts(texts, model, batch_size=BATCH_SIZE):
    if not texts or batch_size < 1:
        raise ValueError("Нужны непустой список текстов и положительный batch_size.")

    # Check every input before encode(), which would silently truncate long text.
    for start in range(0, len(texts), 256):
        encoded = model.tokenizer(
            texts[start:start + 256],
            add_special_tokens=True, truncation=False, verbose=False,
        )
        for offset, token_ids in enumerate(encoded["input_ids"]):
            if len(token_ids) > model.max_seq_length:
                raise ValueError(
                    f"Текст {start + offset} превышает лимит модели: "
                    f"{len(token_ids)} > {model.max_seq_length}."
                )

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
        prompt="",
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.shape != (len(texts), EMBEDDING_DIMENSION):
        raise ValueError(f"Неожиданная форма матрицы: {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Векторы содержат NaN или бесконечность.")

    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Векторы не нормализованы.")

    return embeddings


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_embeddings(embeddings, chunk_ids, source_sha256, output_dir=OUTPUT_DIR):
    if embeddings.shape != (len(chunk_ids), EMBEDDING_DIMENSION):
        raise ValueError("Количество векторов не соответствует списку ID.")
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Список chunk_ids содержит повторы.")

    output_dir.mkdir(parents=True, exist_ok=True)
    # Prepare all three files before replacing the previous result.
    with TemporaryDirectory(prefix=".build-", dir=output_dir) as temporary_dir:
        staging = Path(temporary_dir)
        vectors_path = staging / "embeddings.npy"
        ids_path = staging / "chunk_ids.json"
        manifest_path = staging / "manifest.json"

        np.save(vectors_path, embeddings, allow_pickle=False)
        ids_path.write_text(
            json.dumps(chunk_ids, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_name": MODEL_NAME,
            "model_revision": MODEL_REVISION,
            "passage_prefix": PASSAGE_PREFIX,
            "query_prefix": "query: ",
            "max_tokens": MAX_TOKENS,
            "normalize_embeddings": True,
            "batch_size": BATCH_SIZE,
            "shape": list(embeddings.shape),
            "dtype": str(embeddings.dtype),
            "source_file": str(CHUNKS_PATH.relative_to(PROJECT_DIR)),
            "source_sha256": source_sha256,
            "embeddings_sha256": sha256_file(vectors_path),
            "chunk_ids_sha256": sha256_file(ids_path),
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        # Commit the manifest last. Its checksums detect mismatched files
        # if the process is interrupted while replacing an earlier build.
        for filename in ["embeddings.npy", "chunk_ids.json", "manifest.json"]:
            (staging / filename).replace(output_dir / filename)


def main():
    source_sha256 = sha256_file(CHUNKS_PATH)
    chunk_ids, texts = load_chunks(CHUNKS_PATH)
    if sha256_file(CHUNKS_PATH) != source_sha256:
        raise ValueError("Файл фрагментов изменился во время чтения.")

    print("Загружено фрагментов:", len(chunk_ids), flush=True)
    print("Загрузка модели:", MODEL_NAME, flush=True)
    model = load_model()
    print("Проверка длины и создание векторов пакетами по", BATCH_SIZE, flush=True)
    embeddings = encode_texts(texts, model)

    if sha256_file(CHUNKS_PATH) != source_sha256:
        raise ValueError("Файл фрагментов изменился во время вычисления векторов.")
    save_embeddings(embeddings, chunk_ids, source_sha256)

    print("Обработано фрагментов:", len(chunk_ids))
    print("Размер матрицы:", embeddings.shape)
    print("Тип чисел:", embeddings.dtype)
    norms = np.linalg.norm(embeddings, axis=1)
    print("Диапазон норм векторов:", float(norms.min()), float(norms.max()))
    print("Сохранено:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
