import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

MODEL_NAME = "intfloat/multilingual-e5-small"
PASSAGE_PREFIX = "passage: "
MAX_TOKENS = 512
PROJECT_DIR = Path(__file__).resolve().parent


def count_tokens(text, tokenizer):
    return len(tokenizer.encode(
        PASSAGE_PREFIX + text,
        add_special_tokens=True,
        truncation=False,
        verbose=False,
    ))


def split_description(header, description, tokenizer, max_tokens):
    if count_tokens(header, tokenizer) >= max_tokens:
        raise ValueError("Заголовок слишком длинный: нет места для описания.")

    paragraph_ends = [m.end() for m in re.finditer(r"\n[ \t]*\n+", description)]
    paragraph_ends.append(len(description))
    start = 0

    while start < len(description):
        if count_tokens(header + description[start:], tokenizer) <= max_tokens:
            yield start, len(description)
            return

        low, high = start, len(description)
        while low < high:
            middle = (low + high + 1) // 2
            text = header + description[start:middle]
            if count_tokens(text, tokenizer) <= max_tokens:
                low = middle
            else:
                high = middle - 1

        end = low
        if end == start:
            raise ValueError("Не удалось поместить даже один символ описания.")

        candidates = [p for p in paragraph_ends if start < p <= end]
        if not candidates:
            candidates = [m.end() for m in re.finditer(r"\s+", description[start:end])]
            candidates = [start + p for p in candidates]

        for candidate in reversed(candidates):
            if count_tokens(header + description[start:candidate], tokenizer) <= max_tokens:
                end = candidate
                break

        yield start, end
        start = end


def chunk_document(document, tokenizer, max_tokens=MAX_TOKENS):
    description = document["description"]
    text = document["text"]
    if not description or not text.endswith(description):
        raise ValueError(
            f"{document['document_id']}: text должен заканчиваться description."
        )

    header = text[:-len(description)]
    if count_tokens(text, tokenizer) <= max_tokens:
        spans = [(0, len(description))]
    else:
        spans = list(split_description(header, description, tokenizer, max_tokens))

    metadata = {
        key: value for key, value in document.items()
        if key not in {"text", "description", "description_raw"}
    }
    chunks = []
    for index, (start, end) in enumerate(spans):
        body = description[start:end]
        chunk_text = header + body
        token_count = count_tokens(chunk_text, tokenizer)
        if token_count > max_tokens:
            raise ValueError(f"Фрагмент превышает лимит: {document['document_id']}")
        chunks.append({
            **metadata,
            "chunk_id": f"{document['document_id']}::chunk:{index:04d}",
            "chunk_index": index,
            "chunk_count": len(spans),
            "char_start": start,
            "char_end": end,
            "description": body,
            "text": chunk_text,
            "token_count": token_count,
            "embedding_model": MODEL_NAME,
            "embedding_prefix": PASSAGE_PREFIX,
        })

    if "".join(chunk["description"] for chunk in chunks) != description:
        raise ValueError(f"Потерян текст: {document['document_id']}")
    return chunks


def main():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    processed_dir = PROJECT_DIR / "data/processed"
    source_path = processed_dir / "documents.jsonl"
    output_path = processed_dir / "chunks.jsonl"
    document_count = split_count = chunk_count = longest = 0
    seen_ids = set()
    temporary_path = None

    try:
        with source_path.open(encoding="utf-8") as source, NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=processed_dir,
            prefix="chunks-", suffix=".tmp", delete=False,
        ) as output:
            temporary_path = Path(output.name)
            for line in source:
                if not line.strip():
                    continue
                document = json.loads(line)
                document_id = document["document_id"]
                if document_id in seen_ids:
                    raise ValueError(f"Повторяющийся ID: {document_id}")
                seen_ids.add(document_id)
                chunks = chunk_document(document, tokenizer)
                document_count += 1
                split_count += len(chunks) > 1
                for chunk in chunks:
                    output.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                    chunk_count += 1
                    longest = max(longest, chunk["token_count"])

        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    print("Исходных документов:", document_count)
    print("Разделено документов:", split_count)
    print("Получено фрагментов:", chunk_count)
    print("Максимум токенов с префиксом и служебными токенами:", longest)
    print("Сохранено:", output_path)


if __name__ == "__main__":
    main()