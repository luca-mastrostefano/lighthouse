"""Cross-slide contradiction detection via Z3.

Claims describing the same (metric, entity, period) must agree. We give each such
group a single real variable and assert that it lies within each claim's tolerance
band. If the conjunction is UNSAT, the claims contradict -- and Z3's unsat core hands
back the *minimal conflicting set*, so the violation points at exactly the claims that
disagree (e.g. EBITDA = EUR 42M on slide 3 vs EUR 39M on slide 14).

This is the legitimate formal-methods core of the gate: a solver proving that no single
value can satisfy all the deck's assertions at once.
"""

from __future__ import annotations

from collections import defaultdict

from z3 import And, Bool, Real, Solver, sat, unsat

from lighthouse.ir import Claim, DeckIR
from lighthouse.verify.base import Violation

REL_TOL = 0.01  # tolerance bands; non-overlapping bands => contradiction


def _group_key(c: Claim) -> tuple[str, str, str]:
    return (c.metric, c.entity, c.period)


class CrossSlideConsistency:
    name = "cross_slide_consistency"
    severity = "hard"

    def targets(self, ir: DeckIR) -> list[str]:
        groups: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        for c in ir.claims:
            groups[_group_key(c)].append(c.id)
        return [cid for ids in groups.values() if len(ids) > 1 for cid in ids]  # only compared groups

    def check(self, ir: DeckIR) -> list[Violation]:
        groups: dict[tuple[str, str, str], list[Claim]] = defaultdict(list)
        for c in ir.claims:
            groups[_group_key(c)].append(c)

        out: list[Violation] = []
        for key, claims in groups.items():
            if len(claims) < 2:
                continue
            conflict = self._minimal_conflict(claims)
            if conflict:
                metric, entity, period = key
                vals = ", ".join(f"{ir.claim(cid).value:.4g}" for cid in conflict)
                out.append(
                    Violation(
                        self.name,
                        self.severity,
                        " & ".join(conflict),
                        f"contradictory values for {metric}/{entity}/{period}: {vals}",
                        "reconcile these claims to a single grounded value",
                    )
                )
        return out

    def _minimal_conflict(self, claims: list[Claim]) -> list[str]:
        """Return the claim ids in a minimal unsatisfiable subset, or [] if consistent."""
        x = Real("x")
        s = Solver()
        trackers: dict[str, Claim] = {}
        for c in claims:
            p = Bool(f"p_{c.id}")
            trackers[f"p_{c.id}"] = c
            band = And(x >= c.value * (1 - REL_TOL), x <= c.value * (1 + REL_TOL))
            s.assert_and_track(band, p)
        if s.check() == sat:
            return []
        core = s.unsat_core()
        return [trackers[str(p)].id for p in core]
