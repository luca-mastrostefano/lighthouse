"""Slide density: a content slide should hold one idea, not a wall of text.

From presentation best practice (assertion-evidence): a few short bullets and a concise
title per slide. Encoding it as a constraint makes "this slide is overcrowded / will overflow"
a checkable defect instead of something only a human eye (or a visual-QA pass we don't have)
catches. Advisory (`warn`): it guides the reviser toward tighter slides without blocking.
"""

from __future__ import annotations

from lighthouse.ir import DeckIR
from lighthouse.verify.base import Violation

_RANK = {"thesis": 5, "section": 4, "recommendation": 3, "point": 2, "evidence": 1}
MAX_BULLETS = 5
MAX_BODY_WORDS = 45
MAX_TITLE_WORDS = 14


def _by_slide(ir: DeckIR) -> dict[int, list]:
    out: dict[int, list] = {}
    for n in ir.nodes:
        if n.slide is not None:
            out.setdefault(n.slide, []).append(n)
    return out


class SlideDensity:
    name = "slide_density"
    severity = "warn"

    def targets(self, ir: DeckIR) -> list[str]:
        return [n.id for n in ir.nodes if n.slide is not None and n.kind != "evidence"]

    def check(self, ir: DeckIR) -> list[Violation]:
        out: list[Violation] = []
        for slide, nodes in sorted(_by_slide(ir).items()):
            bullets = [n for n in nodes if n.kind == "evidence"]
            lead = max(nodes, key=lambda n: _RANK.get(n.kind, 0))
            body_words = sum(len(b.text.split()) for b in bullets)
            title_words = len(lead.text.split())
            problems = []
            if len(bullets) > MAX_BULLETS:
                problems.append(f"{len(bullets)} bullets (max {MAX_BULLETS})")
            if body_words > MAX_BODY_WORDS:
                problems.append(f"{body_words} body words (max {MAX_BODY_WORDS})")
            if title_words > MAX_TITLE_WORDS:
                problems.append(f"{title_words}-word title (max {MAX_TITLE_WORDS})")
            if problems:
                out.append(
                    Violation(
                        self.name,
                        self.severity,
                        lead.id,
                        f"slide {slide} is over-dense: " + "; ".join(problems),
                        "tighten to one idea per bullet, or split into two slides",
                    )
                )
        return out
