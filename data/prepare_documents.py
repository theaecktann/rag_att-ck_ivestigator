import json
from html.parser import HTMLParser
from pathlib import Path

project_dir = Path(__file__).resolve().parents[1]
processed_dir = project_dir / "data/processed"


class DescriptionParser(HTMLParser):
    formatting_tags = {"code", "b", "strong", "i", "em"}
    line_break_tags = {"br", "p", "div", "pre", "ul", "ol", "li"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in self.line_break_tags:
            self.parts.append("\n")
        elif tag not in self.formatting_tags:
            self.parts.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        if tag in self.line_break_tags:
            self.parts.append("\n")
        elif tag not in self.formatting_tags:
            self.parts.append(f"</{tag}>")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_comment(self, data):
        self.parts.append(f"<!--{data}-->")

source_markup_fixes = {
    "relationship--41118997-c45e-4123-be61-1b0c5d456256": (
        "<MsBuild.exe</code>", "MsBuild.exe"
    ),
    "relationship--70c290d2-6dfc-47bf-9901-c320798989fb": (
        "<curl>curl</code>", "curl"
    ),
    "relationship--8544d4c3-e2e5-44c6-b57d-a169143f49eb": (
        "<sode>ssh_login</code>", "ssh_login"
    ),
}


def clean_description(description, document_id=None):
    if document_id in source_markup_fixes:
        old, new = source_markup_fixes[document_id]
        description = description.replace(old, new)

    parser = DescriptionParser()
    parser.feed(description)
    parser.close()
    return "".join(parser.parts).strip()


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def prepare_documents(document):
    result = dict(document)
    original = document.get("description_raw", document["description"])
    description = clean_description(original, document["document_id"])
    result["description_raw"] = original
    result["description"] = description

    if document["document_kind"] == "technique":
        document_type = (
            "Sub-technique"
            if document["is_subtechnique"] else "Technique"
        )

        header = (
            f"{document_type} : {document['name']}\n"
            f"ATT&CK ID: {document['attack_id']}\n"
            f"Platforms: {', '.join(document['platforms'])}"
        )

    elif document["document_kind"] == "procedure":
        header = (
            f"Subject: {document['subject_name']}\n"
            f"Subject type: {document['subject_type']}\n"
            f"Subject ATT&CK ID: {document['subject_attack_id']}\n"
            f"Relationship: uses\n"
            f"Technique: {document['technique_name']}\n"
            f"Technique ATT&CK ID: {document['technique_attack_id']}"
        )

    else:
        raise ValueError(
            f"Неизвестный тип: {document['document_kind']}"
        )

    result["text"] = f"{header}\n\n{description}"
    return result


def main():
    output_path = processed_dir / "documents.jsonl"
    count = 0

    with output_path.open("w", encoding="utf-8") as output:
        for filename in ["techniques.jsonl", "procedures.jsonl"]:
            for document in read_jsonl(processed_dir / filename):
                prepared = prepare_documents(document)
                output.write(json.dumps(prepared, ensure_ascii=False) + "\n")
                count += 1

    print("Подготовлено документов:", count)


if __name__ == "__main__":
    main()
