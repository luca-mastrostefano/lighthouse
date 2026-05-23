"""A scripted research provider: returns a fixed corpus for any query, records calls."""

from __future__ import annotations

from lighthouse.research import Document


class FakeResearchProvider:
    def __init__(self, docs: list[Document] | None = None):
        self.docs = docs or []
        self.queries: list[str] = []

    def search(self, query: str, max_results: int = 3) -> list[Document]:
        self.queries.append(query)
        return list(self.docs)[:max_results]
