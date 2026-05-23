"""The Source Index: every piece of material a claim can be grounded in.

User-provided data and researched documents live here together, each with provenance.
Claims cite into it by copying a span; `SourceFaithfulness` then checks the value really
appears in that span. User data is added first and is authoritative; researched documents
complement it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class Document:
    source_id: str
    kind: Literal["user_doc", "live_data"]
    content: str
    url: str | None = None
    title: str | None = None


class SourceIndex:
    def __init__(self) -> None:
        self.docs: list[Document] = []

    def add(self, doc: Document) -> None:
        self.docs.append(doc)

    def add_user_data(self, text: str, source_id: str = "user_data") -> None:
        if text.strip():
            self.add(Document(source_id=source_id, kind="user_doc", content=text))

    def corpus(self) -> str:
        """Formatted material for grounding prompts, tagged by source id (user data first)."""
        ordered = sorted(self.docs, key=lambda d: d.kind != "user_doc")
        return "\n\n".join(
            f"[source:{d.source_id}" + (f" url:{d.url}" if d.url else "") + f"] {d.content}"
            for d in ordered
        )

    def __len__(self) -> int:
        return len(self.docs)
