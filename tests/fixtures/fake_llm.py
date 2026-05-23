"""A scripted stand-in for LLMClient: returns queued responses, records prompts.

Lets us test the production reviser/critic logic (prompt assembly, JSON parsing, patch
application) deterministically, with the model's text replaced by canned responses.
"""

from __future__ import annotations

import json

from lighthouse.llm.client import extract_json


class FakeLLM:
    def __init__(self, responses: list[dict | str]):
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def _next(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        r = self._responses.pop(0)
        return r if isinstance(r, str) else json.dumps(r)

    def complete(self, system: str, user: str, max_tokens: int = 2048, tools=None) -> str:
        return self._next(system, user)

    def complete_json(self, system: str, user: str, max_tokens: int = 2048,
                      retries: int = 2, tools=None) -> dict:
        return extract_json(self._next(system, user))

    def complete_tool(self, system: str, user: str, schema: dict, tool_name: str = "emit",
                      max_tokens: int = 4096) -> dict:
        self.calls.append((system, user))
        r = self._responses.pop(0)
        return r if isinstance(r, dict) else extract_json(r)
