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
# word scales, short suffixes, and energy units, all to base units
_SCALES = {
    "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12,
    "k": 1e3, "m": 1e6, "mn": 1e6, "b": 1e9, "bn": 1e9,
    "kwh": 1e3, "mwh": 1e6, "gwh": 1e9, "twh": 1e12,
}
# common spelled-out fractions: a claim stored as 0.667 should match "two-thirds" in prose
_FRACTIONS = {
    "half": 0.5, "third": 1 / 3, "two-thirds": 2 / 3, "two thirds": 2 / 3, "third": 1 / 3,
    "quarter": 0.25, "three-quarters": 0.75, "three quarters": 0.75,
    "fifth": 0.2, "two-fifths": 0.4, "three-fifths": 0.6, "four-fifths": 0.8,
}
# (?![a-z]) stops a scale letter from matching inside a word ("b" of "by"); longer words
# come first in the alternation so they win over the single-letter suffixes.
_NUMBER = re.compile(
    r"(-?\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*(trillion|billion|million|thousand|twh|gwh|mwh|kwh|bn|mn|[kmb]|%)(?![a-z]))?",
    re.IGNORECASE,
)


def _magnitudes(span: str) -> list[float]:
    """Numeric magnitudes in a span, tolerant of unit/scale formatting: word scales
    (billion), energy units (GWh→1e9), percentages, negatives, and 'X in Y' ratios. Both the
    raw and scaled forms are emitted so either storage convention (500 or 5e11) matches."""
    out: list[float] = []
    for num, scale in _NUMBER.findall(span):
        try:
            value = float(num.replace(",", ""))
        except ValueError:
            continue
        s = scale.lower()
        if s == "%":  # sign-agnostic: "-13%"/"fell 20%" -> ±0.13 / ±0.2 and ±13 / ±20
            out += [value, -value, value / 100, -value / 100]
        elif s in _SCALES:
            out += [value, value * _SCALES[s]]
        else:
            out.append(value)
    for a, b in re.findall(r"(\d+)\s+in\s+(\d+)", span):  # "1 in 9" -> 0.111
        if float(b):
            out.append(float(a) / float(b))
    # "10-20%" / "10 to 20%": a midpoint figure (15%) is a faithful summary of the range
    for a, b in re.findall(r"(\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*(\d+(?:\.\d+)?)\s*%", span):
        mid = (float(a) + float(b)) / 2
        out += [mid, -mid, mid / 100, -mid / 100]
    low = span.lower()
    for phrase, val in _FRACTIONS.items():  # spelled-out fractions ("two-thirds" -> 0.667)
        if phrase in low:
            out += [val, val * 100]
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
