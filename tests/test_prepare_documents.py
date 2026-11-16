import unittest

from data.prepare_documents import clean_description, prepare_documents


class CleanDescriptionTests(unittest.TestCase):
    def test_code_keeps_commands_and_placeholders(self):
        source = '<CODE class="example">tool &lt;PID&gt; > /tmp/out</CODE>'
        self.assertEqual(clean_description(source), "tool <PID> > /tmp/out")

    def test_links_and_citations_survive_formatting_cleanup(self):
        source = (
            '<b>Example</b><br>[Tool](https://example.com/path?q=a&x=b) '
            '(Citation: Report)'
        )
        self.assertEqual(
            clean_description(source),
            'Example\n[Tool](https://example.com/path?q=a&x=b) (Citation: Report)',
        )

    def test_literal_angle_brackets_and_xml_are_preserved(self):
        source = r'`C:\Users\<username>\<PID>` and `<script>` and `<MappedFolder>`'
        self.assertEqual(clean_description(source), source)

    def test_only_known_source_records_receive_typo_repairs(self):
        cases = [
            ("relationship--41118997-c45e-4123-be61-1b0c5d456256",
             "<MsBuild.exe</code>", "MsBuild.exe"),
            ("relationship--70c290d2-6dfc-47bf-9901-c320798989fb",
             "<curl>curl</code>", "curl"),
            ("relationship--8544d4c3-e2e5-44c6-b57d-a169143f49eb",
             "<sode>ssh_login</code>", "ssh_login"),
        ]
        for document_id, source, expected in cases:
            with self.subTest(document_id=document_id):
                self.assertEqual(clean_description(source, document_id), expected)
        self.assertEqual(clean_description("<curl>"), "<curl>")

    def test_original_and_metadata_are_preserved(self):
        document = {
            "document_id": "example",
            "document_kind": "technique",
            "name": "Example",
            "attack_id": "T0000",
            "is_subtechnique": False,
            "platforms": ["Linux"],
            "description": "Run <code>tool &lt;PID&gt;</code>.",
            "references": [{"source_name": "Report", "url": "https://example.com"}],
        }
        result = prepare_documents(document)
        self.assertEqual(result["description"], "Run tool <PID>.")
        self.assertEqual(result["description_raw"], document["description"])
        self.assertEqual(result["references"], document["references"])
        self.assertEqual(document["description"], "Run <code>tool &lt;PID&gt;</code>.")
        self.assertEqual(prepare_documents(result), result)


if __name__ == "__main__":
    unittest.main()
