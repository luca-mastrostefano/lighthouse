"""M2 verification: the loop converges, respects budget, and escapes oscillation."""

from lighthouse.ir import DeckIR, SourceRef
from lighthouse.loop import LoopController
from lighthouse.verify import Violation, hard_count, run_all
from lighthouse.verify.numeric import _recompute
from tests.fixtures.gold import build_gold_deck

# span carries the figure so the repaired claim is also source-faithful
PATCH = SourceRef(source_id="patched", span="reconciled: EUR 128.0M", kind="user_doc")


def fixing_reviser(ir: DeckIR, violations: list[Violation]) -> DeckIR:
    """Realistic local repair: recompute bad derived values, ground unsourced claims."""
    ir = ir.model_copy(deep=True)
    for v in violations:
        if v.constraint == "numeric_consistency":
            c = ir.claim(v.location)
            expected = _recompute(c.metric, [ir.claim(i).value for i in c.derived_from])
            if expected is not None:
                c.value = expected
        elif v.constraint == "grounding":
            ir.claim(v.location).source_ref = PATCH
    return ir


def test_converges_on_multiple_defects():
    deck = build_gold_deck()
    deck.claim("rev_growth_fy24").value = 0.12  # numeric defect
    deck.claim("rev_fy24").source_ref = None  # grounding defect
    assert hard_count(run_all(deck)) == 2

    result = LoopController(fixing_reviser).run(deck)
    assert result.status == "converged"
    assert hard_count(result.final_violations) == 0
    assert result.score_history[-1] == 0
    assert result.score_history[0] > result.score_history[-1]  # gradient descended


def test_budget_exhausted_when_repairs_too_slow():
    deck = build_gold_deck()
    for i in range(3):  # three ungrounded claims
        c = deck.claim("rev_fy24").model_copy(update={"id": f"extra_{i}", "source_ref": None})
        deck.claims.append(c)

    def one_at_a_time(ir, violations):
        ir = ir.model_copy(deep=True)
        ir.claim(violations[0].location).source_ref = PATCH  # fix only the first
        return ir

    result = LoopController(one_at_a_time, max_iterations=2).run(deck)
    assert result.status == "budget_exhausted"
    assert hard_count(result.final_violations) >= 1  # still dirty


def test_oscillation_is_detected_and_escalated():
    deck = build_gold_deck()
    deck.claim("rev_growth_fy24").value = 0.12

    def toggling_reviser(ir, violations):
        ir = ir.model_copy(deep=True)
        c = ir.claim("rev_growth_fy24")
        c.value = 0.20 if c.value == 0.12 else 0.12  # never the truth
        return ir

    result = LoopController(toggling_reviser, max_iterations=50).run(deck)
    assert result.status == "oscillation"
    assert result.iterations < 50  # bailed out early, did not burn the budget
