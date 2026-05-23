"""Project the verified IR onto slide specs.

Every figure on a slide is pulled *from the ledger by claim id* -- the renderer never
invents or restates a number. That is what makes "the chart ties to the ledger" true by
construction rather than by hope: if the gate passed, the rendered figures are exactly
the values the gate checked.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lighthouse.ir import DeckIR

# higher rank -> better slide title
_TITLE_RANK = {"thesis": 5, "section": 4, "recommendation": 3, "point": 2, "evidence": 1}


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
                title=title_node.text,
                bullets=[n.text for n in rest],
                figures=figures,
            )
        )
    return specs
