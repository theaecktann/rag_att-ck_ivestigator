"""List documented group-to-technique relationships from the ATT&CK corpus."""

import json
import re
from pathlib import Path

from search_hybrid import TECHNIQUE_ID

DOCUMENTS_PATH = Path(__file__).resolve().parent / "data/processed/documents.jsonl"
GROUP_LIST = re.compile(
    r"^(?:какие\s+(?:группы|группировки)\b|"
    r"перечисли(?:те)?\s+(?:все\s+)?(?:группы|группировки)\b|"
    r"(?:which|what|list(?:\s+all)?)\s+groups\b)",
    re.IGNORECASE,
)
USES = re.compile(r"\b(?:uses|used|использовал[аи]?)\b", re.IGNORECASE)
DISJUNCTION = re.compile(r"(?<!-)\b(?:или|либо|or)\b", re.IGNORECASE)


def answer_group_relations(question, documents_path=DOCUMENTS_PATH):
    """Return cited groups that have a direct uses link to each requested technique."""
    question = question.strip()
    if not GROUP_LIST.match(question) or not USES.search(question) or DISJUNCTION.search(question):
        return None

    attack_ids = tuple(dict.fromkeys(match.group().upper() for match in TECHNIQUE_ID.finditer(question)))
    if not attack_ids:
        return None

    uses_by_technique = {attack_id: {} for attack_id in attack_ids}
    known_ids = set()
    with documents_path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            document = json.loads(line)
            if document.get("document_kind") == "technique":
                known_ids.add(document["attack_id"])
            technique = document.get("technique_attack_id")
            if (technique in uses_by_technique and document.get("relationship_type") == "uses"
                    and document.get("subject_type") == "intrusion-set"):
                groups = uses_by_technique[technique]
                groups.setdefault(document["subject_id"], []).append(document)

    missing = [attack_id for attack_id in attack_ids if attack_id not in known_ids]
    if missing:
        return f"В корпусе отсутствуют карточки для {', '.join(missing)}.", {}

    group_ids = set.intersection(*(set(groups) for groups in uses_by_technique.values()))
    techniques = ", ".join(attack_ids)
    criteria = f"с прямой связью uses для каждой указанной техники ({techniques})"
    if not group_ids:
        return f"В корпусе нет групп {criteria}.", {}

    first_technique = uses_by_technique[attack_ids[0]]
    ordered_ids = sorted(group_ids, key=lambda group: (first_technique[group][0]["subject_name"].casefold(), group))
    sources = {}
    lines = [f"В корпусе найдено групп {criteria}: {len(group_ids)}."]
    for group in ordered_ids:
        name = first_technique[group][0]["subject_name"]
        citations = []
        for attack_id in attack_ids:
            for record in uses_by_technique[attack_id][group]:
                number = len(sources) + 1
                sources[number] = record
                citations.append(f"{attack_id} [{number}]")
        lines.append(f"- {name} ({', '.join(citations)})")
    return "\n".join(lines), sources
