import json 
from pathlib import Path

from transformers import AutoTokenizer

project_dir = Path(__file__).resolve().parent
documents_path = project_dir / "data/processed/documents.jsonl"

model_name = "intfloat/multilingual-e5-small"
max_tokens = 512

tokenizer = AutoTokenizer.from_pretrained(model_name)

lengths = []

with documents_path.open(encoding="utf-8") as file:
    for line in file:
        if not line.strip():
            continue

        document = json.loads(line)
        text = "passage: " + document["text"]

        token_ids = tokenizer.encode(
            text,
            add_special_tokens = True,
            truncation = False,
        )

        lengths.append({
            "document_id" : document["document_id"],
            "document_kind" : document["document_kind"],
            "tokens" : len(token_ids),
        })

oversized = [
    item for item in lengths if item["tokens"] > max_tokens
]

print("Всего документов:", len(lengths))
print("Максимальная длина:", max(item["tokens"] for item in lengths))
print("Длиннее лимита:", len(oversized))

for item in sorted(
    oversized,
    key=lambda item: item["tokens"],
    reverse=True,
)[:10]:
    print(item)