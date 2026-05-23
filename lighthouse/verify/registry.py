"""Assembles the active constraint set and runs the gate.

`run_all` is the single entry point the loop controller calls. Weighting by severity
gives the loop its gradient (something to drive toward zero).
"""

from __future__ import annotations

from lighthouse.ir import DeckIR
from lighthouse.verify.base import Constraint, Violation
from lighthouse.verify.consistency import CrossSlideConsistency
from lighthouse.verify.density import SlideDensity
from lighthouse.verify.faithfulness import SourceFaithfulness
from lighthouse.verify.grounding import AssumptionsFlagged, Grounding
from lighthouse.verify.numeric import NumericConsistency
from lighthouse.verify.prose import ProseGrounding
from lighthouse.verify.structure import OrphanSlides, PromisePayoff, RequiredStructure

SEVERITY_WEIGHT = {"hard": 100, "warn": 10, "style": 1}


def default_constraints() -> list[Constraint]:
    return [
        NumericConsistency(),
        Grounding(),
        SourceFaithfulness(),
        ProseGrounding(),  # figures written into bullets must trace to a claim, like claim values
        AssumptionsFlagged(),
        CrossSlideConsistency(),
        RequiredStructure(),
        PromisePayoff(),
        OrphanSlides(),
        SlideDensity(),  # advisory: keep a slide to a few short bullets so it doesn't overflow
    ]


def run_all(ir: DeckIR, constraints: list[Constraint] | None = None) -> list[Violation]:
    constraints = constraints if constraints is not None else default_constraints()
    out: list[Violation] = []
    for c in constraints:
        out.extend(c.check(ir))
    return out


def weighted_score(violations: list[Violation]) -> int:
    """Loop gradient: lower is better, 0 means no violations."""
    return sum(SEVERITY_WEIGHT[v.severity] for v in violations)


def hard_count(violations: list[Violation]) -> int:
    return sum(1 for v in violations if v.severity == "hard")
