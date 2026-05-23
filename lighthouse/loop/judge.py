"""Soft quality judge for the un-formalizable layer.

The formal gate is necessary but not sufficient: it certifies the *absence of defects*,
not that the story is compelling. The judge scores narrative quality with an LLM rubric
and returns a float in [0, 1]. The loop keeps polishing until this score plateaus, so a
hard-clean deck is still pushed toward "good," not just "not wrong."

Kept behind the same `Judge` protocol the controller expects, so a deterministic stub
can stand in during tests.
"""

from __future__ import annotations

from lighthouse.ir import DeckIR
from lighthouse.llm import LLMClient

RUBRIC = """You are a demanding managing director scoring an investment deck's NARRATIVE
(not its facts -- a separate gate verifies correctness). Judge: a sharp thesis, a story that
builds to the recommendation, no redundancy, and the right arc for a finance audience.

Score 0.0-1.0 and be discriminating -- most drafts are mediocre, so do not default to high:
  - 0.9-1.0: exceptional; nothing material left to improve.
  - 0.7-0.8: solid, with a few clear weaknesses.
  - 0.4-0.6: serviceable but the story has real gaps.
  - below 0.4: weak or disjointed.
First identify the single weakest aspect, then let it pull the score down accordingly; the
rationale must name that weakness."""

SCORE_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "number"}, "rationale": {"type": "string"}},
    "required": ["score", "rationale"],
}


class LLMJudge:
    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()

    def score(self, ir: DeckIR) -> float:
        if not ir.nodes:
            return 0.0  # nothing to score yet
        outline = "\n".join(f"[slide {n.slide}] {n.kind}: {n.text}" for n in ir.nodes)
        out = self.llm.complete_tool(RUBRIC, outline, SCORE_SCHEMA, max_tokens=256)
        try:  # forced tool output is reliable; still clamp to [0,1] against a stray value
            return max(0.0, min(1.0, float(out.get("score", 0.0))))
        except (TypeError, ValueError):
            return 0.0
