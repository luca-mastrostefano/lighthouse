"""Project the verified IR onto slide specs.

Every figure on a slide is pulled *from the ledger by claim id* -- the renderer never
invents or restates a number. That is what makes "the chart ties to the ledger" true by
construction rather than by hope: if the gate passed, the rendered figures are exactly
the values the gate checked.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from lighthouse.ir import DeckIR

# higher rank -> better slide title
_TITLE_RANK = {"thesis": 5, "section": 4, "recommendation": 3, "point": 2, "evidence": 1}

# Render caps for a title / a bullet. The finalize `fit_text_step` asks the model to shorten any
# line that overruns these, so they are the target it tightens toward; `_fit` is the last-resort
# backstop if a line is still over-cap at render time.
TITLE_LIMIT = 117
BULLET_LIMIT = 195


def _fit(text: str, limit: int) -> str:
    """Render-time cap so a slide never gets a giant title/bullet, whoever wrote the node
    (writer, reviser, or planner). Keep WHOLE sentences up to `limit` -- so a capped line ends
    cleanly, not mid-word. Only ellipsize when a single sentence itself overruns, and then at a
    clause/word boundary."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    kept = ""
    for s in re.split(r"(?<=[.!?])\s+", text):
        cand = f"{kept} {s}".strip() if kept else s
        if kept and len(cand) > limit:
            return kept              # drop the trailing sentence that wouldn't fit -- no "…"
        kept = cand
        if len(kept) > limit:
            break                    # the first sentence alone overruns -> ellipsize below
    head = text[:limit]
    cut = max(head.rfind(", "), head.rfind("; "))   # prefer a clause boundary
    return (head[:cut] if cut > limit * 0.6 else head.rsplit(" ", 1)[0]) + "…"


@dataclass
class Figure:
    claim_id: str
    label: str
    value: float
    unit: str


@dataclass
class SlideSpec:
    slide: int
    title: str
    bullets: list[str] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)


def build_slides(ir: DeckIR) -> list[SlideSpec]:
    by_slide: dict[int, list] = {}
    for n in ir.nodes:
        if n.slide is None:
            continue
        by_slide.setdefault(n.slide, []).append(n)

    specs: list[SlideSpec] = []
    for slide_no in sorted(by_slide):
        nodes = sorted(by_slide[slide_no], key=lambda n: _TITLE_RANK[n.kind], reverse=True)
        title_node, rest = nodes[0], nodes[1:]

        figures: list[Figure] = []
        for n in nodes:
            for cid in n.claim_ids:
                c = ir.claim(cid)  # value sourced from the ledger, not the prose
                figures.append(
                    Figure(claim_id=c.id, label=f"{c.metric} {c.period}", value=c.value, unit=c.unit)
                )

        specs.append(
            SlideSpec(
                slide=slide_no,
                title=_fit(title_node.text, TITLE_LIMIT),
                bullets=[_fit(n.text, BULLET_LIMIT) for n in rest],
                figures=figures,
            )
        )
    return specs
