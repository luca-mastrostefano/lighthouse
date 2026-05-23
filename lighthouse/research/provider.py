"""Research providers: turn a query into grounded documents.

`ResearchProvider` is the seam -- tests inject a fake corpus, production uses Anthropic's
server-side web search. The provider's job is only retrieval + provenance; deciding *what*
to search for, and grounding claims in the results, happens in the derive steps and is
checked by the gate.
"""

from __future__ import annotations

from typing import Protocol

from lighthouse.llm import LLMClient
from lighthouse.research.sources import Document

RESEARCH_SYSTEM = """You are a research analyst with web search. Find factual, current
information answering the query, prioritizing concrete figures with their sources.
Return ONLY JSON: {"documents": [{"source_id","url","title","content"}]} where "content"
holds the key facts (exact figures and dates) copied faithfully from the source, and
"source_id" is a short slug. Prefer primary sources (filings, official statistics)."""


class ResearchProvider(Protocol):
    def search(self, query: str, max_results: int = 3) -> list[Document]: ...


class NullResearchProvider:
    """No-op provider for offline runs; the deck is built from user data alone."""

    def search(self, query: str, max_results: int = 3) -> list[Document]:
        return []


class AnthropicWebSearchProvider:
    def __init__(self, llm: LLMClient | None = None, max_uses: int = 5):
        self.llm = llm or LLMClient()
        self.max_uses = max_uses

    def search(self, query: str, max_results: int = 3) -> list[Document]:
        tools = [{"type": "web_search_20250305", "name": "web_search", "max_uses": self.max_uses}]
        try:
            data = self.llm.complete_json(RESEARCH_SYSTEM, query, max_tokens=4096, tools=tools)
        except ValueError:
            return []  # research is best-effort; an unparseable response just yields no docs
        docs: list[Document] = []
        for d in data.get("documents", [])[:max_results]:
            if not isinstance(d, dict) or not d.get("content"):
                continue
            docs.append(
                Document(
                    source_id=d.get("source_id") or "web",
                    kind="live_data",
                    content=d["content"],
                    url=d.get("url"),
                    title=d.get("title"),
                )
            )
        return docs
