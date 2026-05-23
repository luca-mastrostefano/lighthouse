"""Soft quality judge for the un-formalizable layer.

The formal gate is necessary but not sufficient: it certifies the *absence of defects*,
not that the story is compelling. The judge scores narrative quality with an LLM rubric
and returns a float in [0, 1]. The loop keeps polishing until this score plateaus, so a
hard-clean deck is still pushed toward "good," not just "not wrong."

Kept behind the same `Judge` protocol the controller expects, so a deterministic stub
can stand in during tests.
"""

from __future__ import annotations

import json

from lighthouse.ir import DeckIR
from lighthouse.llm import LLMClient

RUBRIC = """You are a managing director reviewing an investment presentation.
Score the narrative on a 0.0-1.0 scale for: a clear thesis, a story that builds to the
recommendation, no redundancy, and an appropriate arc for a finance audience.
Return ONLY JSON: {"score": <float>, "rationale": "<one sentence>"}."""


class LLMJudge:
    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()

    def score(self, ir: DeckIR) -> float:
        if not ir.nodes:
            return 0.0  # nothing to score yet
        outline = "\n".join(
            f"[slide {n.slide}] {n.kind}: {n.text}" for n in ir.nodes
        )
        raw = self.llm.complete(system=RUBRIC, user=outline, max_tokens=256)
        try:
            return float(json.loads(raw)["score"])
        except (ValueError, KeyError, json.JSONDecodeError):
            return 0.0
