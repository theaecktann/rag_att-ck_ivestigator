"""Inline terminal presentation for RAG ATT&CK Investigator."""

import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from build_context import chunk_urls

THEME = Theme({
    "heading": "bold cyan",
    "label": "bold",
    "key": "bold bright_blue",
    "muted": "dim",
    "link_text": "blue",
})
SECTION_WIDTH = 84
WIDE_WIDTH = 80


class TerminalView:
    def __init__(self, *, color, ascii_only=False):
        options = {"theme": THEME, "color_system": "auto" if color else None,
                   "markup": False, "highlight": False, "emoji": False}
        self.output = Console(file=sys.stdout, **options)
        self.status = Console(file=sys.stderr, **options)
        self.ascii_only = ascii_only

    def start(self, title):
        width = min(self.status.width, SECTION_WIDTH)
        self.status.print(Text(title, style="heading"), width=width)
        self.status.print(Text(("-" if self.ascii_only else "─") * width, style="muted"))

    def choose_backend(self):
        width = min(self.status.width, SECTION_WIDTH)
        local = Text.assemble(("[1] ", "key"), ("Ollama", "label"), ("  Локальная модель", "muted"))
        hosted = Text.assemble(("[2] ", "key"), ("API", "label"), ("  Внешний провайдер", "muted"))
        if width >= WIDE_WIDTH:
            menu = Table.grid(padding=(0, 2))
            menu.add_row(local, hosted)
            self.status.print(menu, width=width)
        else:
            self.status.print(local, hosted, sep="\n", width=width)
        return self.prompt("Режим (Enter: Ollama)")

    def prompt(self, label):
        self.status.print(Text(f"{label}: ", style="label"), end="", soft_wrap=True)
        return input().strip()

    def step(self, message):
        self.status.print(Text(message, style="muted"), width=min(self.status.width, SECTION_WIDTH))

    def answer(self, answer, sources, sanitize):
        width = min(self.output.width, SECTION_WIDTH)
        self.output.print(Text("Ответ", style="heading"), width=width)
        body = sanitize(answer)
        self.output.print(Text(body) if self.ascii_only else Markdown(body, hyperlinks=False), width=width)
        if not sources:
            return

        self.output.print()
        self.output.print(Text(f"Источники ({len(sources)})", style="heading"), width=width)
        for number, chunk in sources.items():
            label = chunk.get("subject_name") or chunk.get("name") or chunk.get("technique_name")
            urls = chunk_urls(chunk)
            record_id = chunk.get("chunk_id") or chunk["document_id"]
            title = label or record_id
            technique = chunk.get("technique_attack_id") or chunk.get("attack_id")
            if label and technique:
                title = f"{title} ({technique})"
            self.output.print(Text.assemble((f"[{number}] ", "key"), sanitize(title)), width=width)
            for link in urls or ([record_id] if label else []):
                self.output.print(Text("    " + sanitize(link), style="link_text"), width=width)
