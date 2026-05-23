"""Source faithfulness: a claim's value must actually appear in its cited span.

The formal gate otherwise only checks the IR against itself, so a mis-extraction --
a claim that says 128M while its source span reads "EUR 120.0M" -- passes every other
check with full confidence. This is the one place we re-ground the IR against something
outside it, turning "is the whole deck true?" into the checkable "does this figure match
its one cited span?".

Only grounded (user_doc / live_data) claims are checked; derived claims are covered by
the numeric constraint, and assumptions carry no source figure.
"""

from __future__ import annotations

import re

from lighthouse.ir import DeckIR
from lighthouse.verify.base import Violation

REL_TOL = 0.01
_SCALE = {"k": 1e3, "m": 1e6, "mn": 1e6, "b": 1e9, "bn": 1e9}
# the (?![a-z]) stops a scale letter from matching inside a word ("b" of "by", "m" of "may")
_NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(bn|mn|k|m|b|%)?(?![a-z])", re.IGNORECASE)


def _magnitudes(span: str) -> list[float]:
    """Every numeric magnitude in the span, scaled by any k/m/bn suffix. A percentage is
    emitted both as written (55) and as a ratio (0.55), since claims store ratios as decimals."""
    out: list[float] = []
    for num, suffix in _NUMBER.findall(span):
        try:
            value = float(num.replace(",", ""))
        except ValueError:
            continue
        suffix = suffix.lower()
        if suffix in _SCALE:
            out.append(value * _SCALE[suffix])
        elif suffix == "%":
            out.extend([value, value / 100])
        else:
            out.append(value)
    return out


def _appears(value: float, magnitudes: list[float]) -> bool:
    tol = REL_TOL * max(abs(value), 1.0)
    return any(abs(m - value) <= tol for m in magnitudes)


class SourceFaithfulness:
    name = "source_faithfulness"
    severity = "hard"

    def targets(self, ir: DeckIR) -> list[str]:
        return [c.id for c in ir.claims
                if c.source_ref and c.source_ref.kind in ("user_doc", "live_data")]

    def check(self, ir: DeckIR) -> list[Violation]:
        out: list[Violation] = []
        for c in ir.claims:
            if c.source_ref is None or c.source_ref.kind not in ("user_doc", "live_data"):
                continue
            if not _appears(c.value, _magnitudes(c.source_ref.span)):
                out.append(
                    Violation(
                        self.name,
                        self.severity,
                        c.id,
                        f"{c.metric} stated as {c.value:.4g} but cited span "
                        f"'{c.source_ref.span}' does not contain that value",
                        "correct the value to match the source, or fix the citation",
                    )
                )
        return out
