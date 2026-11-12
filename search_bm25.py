import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

project_dir = Path(__file__).resolve().parent
documents_path = project_dir / "data/processed/documents.jsonl"

def tokenize(text):
    return re.findall(r"[a-z0-9]+",text.lower())

with documents_path.open(encoding = "utf-8") as file:
    documents = [
        json.loads(line) for line in file if line.strip()
    ]

tokenized_documents = [
    tokenize(document["text"]) for document in documents
]

index = BM25Okapi(tokenized_documents)

def search(query,top_k = 5):
    tokens = tokenize(query)
    if not tokens:
        return []

    scores = index.get_scores(tokens)

    best_indices = sorted(
        range(len(documents)),
        key = lambda i: scores[i],
        reverse = True,
    )

    return[
        {
            "score" : float(scores[i]),
            "document" : documents[i],
        }
        for i in best_indices if scores[i]>0
    ][:top_k]

if __name__ == "__main__":
    query = input("Поисковый запрос:")
    results = search(query)

    if not results:
        print('Совпадений не найдено')

    for position,result in enumerate(results,start=1):
        document = result["document"]

        print(f"\nРезультат {position}")
        print("Оценка BM25:", round(result["score"], 2))
        print("Тип:", document["document_kind"])
        print("ID:", document["document_id"])
        print(document["text"])