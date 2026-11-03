import json
from pathlib import Path

project_dir = Path("/home/aecktann/projects/rag")
source_path = project_dir / "data/raw/enterprise-attack-20.0.json"

with source_path.open(encoding="utf-8") as file:
    objects = json.load(file)["objects"]

active_objects = {
    obj["id"]: obj for obj in objects 
    if not obj.get("revoked",False)
    and not obj.get("x_mitre_deprecated",False)
}

def get_attack_id(obj):
    return next(
    (
        ref["external_id"] for ref in obj.get("external_references",[])
        if ref.get("source_name") == "mitre-attack"
        and ref.get("external_id") 
    ),
    None,
)

procedures = []

for relation in active_objects.values():
    if relation["type"] != "relationship":
        continue

    if relation["relationship_type"] != "uses":
        continue

    subject = active_objects.get(relation["source_ref"])
    technique = active_objects.get(relation["target_ref"])

    if subject is None or technique is None:
        continue

    if technique["type"] != "attack-pattern":
        continue

    description = relation.get("description","").strip()
    if not description:
        continue

    procedures.append({
        "document_id" : relation["id"],
        "document_kind" : "procedure",
        "relationship_type" : "uses",
        "subject_id" : subject["id"],
        "subject_type" : subject["type"],
        "subject_name" : subject["name"],
        "subject_attack_id" : get_attack_id(subject),
        "technique_id" : technique["id"],
        "technique_name" : technique["name"],
        "technique_attack_id" : get_attack_id(technique),
        "description" : description,
        "references" : relation.get("external_references",[]),
        "attack_release" : "20.0",
    })

output_path = project_dir / "data/processed/procedures.jsonl"
output_path.parent.mkdir(parents=True,exist_ok=True)

with output_path.open("w",encoding="utf-8")as file:
    for document in procedures:
        file.write(json.dumps(document,ensure_ascii=False)+"\n")