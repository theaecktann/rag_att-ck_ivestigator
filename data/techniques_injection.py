import json
from pathlib import Path

project_dir = Path("/home/aecktann/projects/rag")
source_path = project_dir / "data/raw/enterprise-attack-20.0.json"

with source_path.open(encoding="utf-8") as file:
    bundle = json.load(file)

objects = bundle["objects"]

techniques = [
    obj
    for obj in objects if obj["type"] == "attack-pattern"
    and not obj.get("revoked",False)
    and not obj.get("x_mitre_deprecated",False)
]

documents = []

for technique in techniques:
    attack_reference = next(
        (
            ref
            for ref in technique.get("external_references",[])
            if ref.get("source_name") == "mitre-attack"
        ),
        {},
    )
    documents.append({
        "document_id" : technique["id"],
        "document_kind" : "technique",
        "attack_id" : attack_reference.get("external_id"),
        "name" : technique["name"],
        "description" : technique.get("description",""),
        "platforms" : technique.get("x_mitre_platforms",[]),
        "is_subtechnique" : technique.get("x_mitre_is_subtechnique",False),
        "source_url" : attack_reference.get("url"),
        "references" : technique.get("external_references",[]),
        "attack_release" : "20.0"
    })

powershell = next(
    doc for doc in documents
    if doc["attack_id"] == "T1059.001"
)

print(powershell["name"])
print(powershell["description"])

output_path = project_dir / "data/processed/techniques.jsonl"
output_path.parent.mkdir(parents = True,exist_ok=True)

with output_path.open("w",encoding="utf-8") as file:
    for document in documents:
        file.write(json.dumps(document,ensure_ascii=False) + "\n")

print("Сохранено документов:",len(documents))
print("Файл:",output_path)