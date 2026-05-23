"""Ablation: how many seeded defects does the gate catch, vs a no-verifier baseline?

The baseline models "standard methods" -- generate and ship, no verification -- so it
catches nothing by construction. The point of the harness is the gap: the gate must
catch every seeded defect class while raising zero false positives on the clean deck.
That pairing (perfect recall on defects, zero false positives on the gold deck) is the
headline number for the interview, not a hand-wave that it's "more rigorous."
"""

from __future__ import annotations

from lighthouse.ir import ArgumentNode, Claim, DeckIR, SourceRef
from lighthouse.verify import run_all
from tests.fixtures.gold import build_gold_deck


def _numeric_mismatch(d: DeckIR) -> DeckIR:
    d.claim("rev_growth_fy24").value = 0.12  # truth ~0.067
    return d


def _contradiction(d: DeckIR) -> DeckIR:
    d.claims.append(
        Claim(
            id="rev_fy24_alt", metric="revenue", entity="AcmeCo", period="FY2024",
            value=139_000_000, unit="EUR",
            source_ref=SourceRef(source_id="appendix", span="139M", kind="user_doc"),
        )
    )
    return d


def _ungrounded(d: DeckIR) -> DeckIR:
    d.claim("rev_fy24").source_ref = None
    return d


def _missing_required_section(d: DeckIR) -> DeckIR:
    d.nodes = [n for n in d.nodes if n.id not in ("sec_risks", "pt_risk")]
    d.edges = [e for e in d.edges if "risk" not in e.src and "risk" not in e.dst]
    return d


def _unsupported_recommendation(d: DeckIR) -> DeckIR:
    d.edges = [e for e in d.edges if e.dst != "rec"]
    return d


def _orphan_slide(d: DeckIR) -> DeckIR:
    d.nodes.append(ArgumentNode(id="floating", kind="point", text="Tangent.", slide=9))
    return d


DEFECTS = {
    "numeric_mismatch": _numeric_mismatch,
    "cross_slide_contradiction": _contradiction,
    "ungrounded_figure": _ungrounded,
    "missing_required_section": _missing_required_section,
    "unsupported_recommendation": _unsupported_recommendation,
    "orphan_slide": _orphan_slide,
}


def run_ablation() -> dict:
    per_defect = {
        name: {"with_gate": bool(run_all(mut(build_gold_deck()))), "without_gate": False}
        for name, mut in DEFECTS.items()
    }
    n = len(per_defect)
    return {
        "recall_with_gate": sum(r["with_gate"] for r in per_defect.values()) / n,
        "recall_without_gate": 0.0,
        "false_positive_on_clean": bool(run_all(build_gold_deck())),
        "per_defect": per_defect,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_ablation(), indent=2))
