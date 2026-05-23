"""Arithmetic-identity checks: every *derived* claim must recompute from its inputs.

The LLM may assert "revenue grew 12%"; this constraint recomputes the growth from
the two underlying revenue claims and flags the mismatch deterministically. Arithmetic
happens here in Python, never in the model.

Supported derived metrics (extend as the constraint library grows):
  - yoy_growth: derived_from = [current, prior]      -> (cur - prior) / prior
  - ratio / margin: derived_from = [numerator, denom] -> num / denom
"""

from __future__ import annotations

from lighthouse.ir import DeckIR
from lighthouse.verify.base import Violation

REL_TOL = 0.005  # 0.5% relative tolerance for rounding in reported figures


def _recompute(metric: str, inputs: list[float]) -> float | None:
    if metric == "yoy_growth" and len(inputs) == 2:
        cur, prior = inputs
        return (cur - prior) / prior if prior else None
    if metric in ("ratio", "gross_margin", "margin") and len(inputs) == 2:
        num, denom = inputs
        return num / denom if denom else None
    return None  # unknown derived metric -> not our job


class NumericConsistency:
    name = "numeric_consistency"
    severity = "hard"

    def targets(self, ir: DeckIR) -> list[str]:
        return [c.id for c in ir.claims if c.derived_from]

    def check(self, ir: DeckIR) -> list[Violation]:
        out: list[Violation] = []
        for claim in ir.claims:
            if not claim.derived_from:
                continue
            try:
                inputs = [ir.claim(cid).value for cid in claim.derived_from]
            except KeyError as e:
                out.append(
                    Violation(
                        self.name,
                        self.severity,
                        claim.id,
                        f"derived_from references missing claim {e}",
                        "fix the claim reference or add the input claim",
                    )
                )
                continue
            expected = _recompute(claim.metric, inputs)
            if expected is None:
                continue
            denom = abs(expected) if expected else 1.0
            if abs(claim.value - expected) / denom > REL_TOL:
                out.append(
                    Violation(
                        self.name,
                        self.severity,
                        claim.id,
                        f"{claim.metric} stated as {claim.value:.4g} but inputs "
                        f"{claim.derived_from} imply {expected:.4g}",
                        f"set {claim.id}.value to {expected:.4g}",
                    )
                )
        return out
