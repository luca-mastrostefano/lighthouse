"""Grounding: every quantitative claim must be either sourced or derived.

A claim that is neither attributable to a source span nor computed from other claims
is an ungrounded figure -- exactly the kind of hallucinated number that sinks a deck
with a finance audience.
"""

from __future__ import annotations

from lighthouse.ir import DeckIR
from lighthouse.verify.base import Violation


class Grounding:
    name = "grounding"
    severity = "hard"

    def targets(self, ir: DeckIR) -> list[str]:
        return [c.id for c in ir.claims]

    def check(self, ir: DeckIR) -> list[Violation]:
        out: list[Violation] = []
        for claim in ir.claims:
            if claim.source_ref is None and not claim.derived_from:
                out.append(
                    Violation(
                        self.name,
                        self.severity,
                        claim.id,
                        f"claim '{claim.metric}' ({claim.value:.4g} {claim.unit}) "
                        f"has no source and is not derived",
                        "attach a SourceRef or express it as a derived claim",
                    )
                )
        return out


class AssumptionsFlagged:
    """Surfaces claims standing on an assumption rather than a source.

    These pass grounding (they have a source_ref) but must stay visible for review --
    an assumption silently buried in a finance deck is a liability.
    """

    name = "assumptions_flagged"
    severity = "warn"

    def targets(self, ir: DeckIR) -> list[str]:
        return [c.id for c in ir.claims if c.source_ref and c.source_ref.kind == "assumption"]

    def check(self, ir: DeckIR) -> list[Violation]:
        return [
            Violation(
                self.name,
                self.severity,
                c.id,
                f"{c.metric} ({c.value:.4g} {c.unit}) rests on an assumption, not a source",
                "confirm with the client or replace with grounded data",
            )
            for c in ir.claims
            if c.source_ref is not None and c.source_ref.kind == "assumption"
        ]
