"""Prose grounding: every figure written into a slide's text must trace to a ledger claim.

The rest of the gate verifies `ir.claims`, but a number typed straight into a node's prose
bypasses all of it. This closes that hole -- it pulls quantitative figures out of node text
and requires each to match a claim's value (within tolerance), so a hallucinated figure in a
bullet is caught exactly like a bad claim. Only figures carrying a money/percent/scale marker
are checked; bare integers (years, counts, ordinals) are ignored to avoid false positives.
"""

from __future__ import annotations

import re

from lighthouse.ir import DeckIR
from lighthouse.verify.base import Violation
from lighthouse.verify.faithfulness import _appears, _magnitudes

_SCALE = r"(?:trillion|billion|million|thousand|bn|mn|tn|[kmb])"
_FIGURE = re.compile(
    rf"[$€£]\s?\d[\d,]*(?:\.\d+)?\s*{_SCALE}?"                       # $1,415  $1.9B  € 80
    rf"|\d[\d,]*(?:\.\d+)?\s*%"                                      # 45%
    rf"|\d[\d,]*(?:\.\d+)?\s*(?:{_SCALE}|twh|gwh|mwh|kwh)\b",        # 13.6 million  108 kWh
    re.IGNORECASE,
)


def _figures(text: str) -> list[str]:
    return [m.group(0).strip() for m in _FIGURE.finditer(text)]


class ProseGrounding:
    name = "prose_grounding"
    severity = "hard"

    def targets(self, ir: DeckIR) -> list[str]:
        return [n.id for n in ir.nodes if _figures(n.text)]

    def check(self, ir: DeckIR) -> list[Violation]:
        claim_values = [c.value for c in ir.claims]
        out: list[Violation] = []
        for n in ir.nodes:
            for fig in _figures(n.text):
                if not any(_appears(v, _magnitudes(fig)) for v in claim_values):
                    out.append(
                        Violation(
                            self.name,
                            self.severity,
                            n.id,
                            f"figure '{fig}' in slide text is not backed by any claim in the ledger",
                            "use a figure from the ledger (or attach it as a grounded claim), or remove it",
                        )
                    )
        return out
