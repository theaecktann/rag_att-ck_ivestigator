"""Format hybrid search results as numbered evidence for an LLM."""

import argparse

DEFAULT_MAX_CHARS = 8_000


def chunk_urls(chunk):
    urls = [chunk.get("source_url")]
    urls.extend(reference.get("url") for reference in chunk.get("references", []))
    return list(dict.fromkeys(url for url in urls if url))


def format_chunk(chunk, citation_number):
    lines = [
        f"[{citation_number}] {chunk['chunk_id']}",
        chunk["text"].strip(),
    ]
    urls = chunk_urls(chunk)
    if urls:
        lines.append("Источники:")
        lines.extend(f"- {url}" for url in urls)
    return "\n".join(lines)


def build_context(results, max_chars=DEFAULT_MAX_CHARS):
    """Keep whole, unique chunks in search order within a character budget."""
    context, _ = build_context_with_sources(results, max_chars)
    return context


def build_context_with_sources(results, max_chars=DEFAULT_MAX_CHARS):
    """Return the context and its chunks in citation order."""
    if max_chars < 1:
        raise ValueError("max_chars должен быть положительным.")

    separator = "\n\n"
    blocks = []
    sources = []
    seen = set()
    remaining = max_chars
    results = list(results)
    # Reserve the front of the context for all explicitly requested techniques.
    chunks = [result["document"] for result in results if result.get("exact_match")]
    for result in results:
        chunks.append(result["document"])
        chunks.extend(result.get("matched_chunks", []))

    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        if chunk_id in seen:
            continue
        seen.add(chunk_id)

        block = format_chunk(chunk, len(blocks) + 1)
        size = len(block) + (len(separator) if blocks else 0)
        if size > remaining:
            continue

        blocks.append(block)
        sources.append(chunk)
        remaining -= size

    return separator.join(blocks), sources


def main():
    parser = argparse.ArgumentParser(description="Сбор контекста из результатов поиска ATT&CK")
    parser.add_argument("query", nargs="?", help="Поисковый запрос")
    parser.add_argument("--top-k", type=int, default=5, help="Число документов из поиска")
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=True,
                        help="Переранжировать кандидатов с MiniLM (включено по умолчанию)")
    parser.add_argument(
        "--max-chars", type=int, default=DEFAULT_MAX_CHARS,
        help="Лимит символов контекста (по умолчанию %(default)s)",
    )
    args = parser.parse_args()
    if args.top_k < 1 or args.max_chars < 1:
        parser.error("--top-k и --max-chars должны быть положительными.")

    query = args.query if args.query is not None else input("Поисковый запрос: ")
    if not query.strip():
        parser.error("Введите поисковый запрос.")

    from search_hybrid import HybridSearch

    try:
        results = HybridSearch(rerank=args.rerank).search(query, top_k=args.top_k)
        context = build_context(results, max_chars=args.max_chars)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(status=2, message=f"Ошибка: {error}\n")

    if context:
        print(context)
    elif results:
        parser.exit(status=1, message="Ни один фрагмент не поместился в лимит контекста.\n")
    else:
        parser.exit(status=1, message="Поиск не вернул результатов.\n")


if __name__ == "__main__":
    main()
