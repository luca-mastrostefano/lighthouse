"""M3 verification: structural checks flag coherence defects; judge gates termination."""

from lighthouse.ir import ArgumentNode
from lighthouse.loop import LoopController
from lighthouse.verify import run_all
from tests.fixtures.gold import build_gold_deck


def _viol(deck, constraint):
    return [v for v in run_all(deck) if v.constraint == constraint]


def test_gold_deck_is_structurally_clean():
    assert run_all(build_gold_deck()) == []


def test_missing_required_section_caught():
    deck = build_gold_deck()
    deck.nodes = [n for n in deck.nodes if n.id not in ("sec_risks", "pt_risk")]
    deck.edges = [e for e in deck.edges if "risk" not in e.src and "risk" not in e.dst]
    viols = _viol(deck, "required_structure")
    assert any("Risks" in v.message for v in viols)


def test_unsupported_recommendation_caught():
    deck = build_gold_deck()
    deck.edges = [e for e in deck.edges if e.dst != "rec"]  # cut payoff for the promise
    viols = _viol(deck, "promise_payoff")
    assert [v.location for v in viols] == ["rec"]


def test_orphan_slide_caught():
    deck = build_gold_deck()
    deck.nodes.append(
        ArgumentNode(id="floating", kind="point", text="Unrelated tangent.", slide=9)
    )
    viols = _viol(deck, "orphan_slides")
    assert [v.location for v in viols] == ["floating"]


def test_judge_plateau_gates_termination():
    """A hard-clean deck should keep looping for the judge until its score plateaus,
    rather than stopping the instant hard violations hit zero."""

    class IncreasingThenFlatJudge:
        def __init__(self):
            self.calls = 0

        def score(self, ir):
            self.calls += 1
            return min(0.5 + 0.1 * (self.calls - 1), 0.9)  # 0.5,0.6,..0.9,0.9,...

    judge = IncreasingThenFlatJudge()
    noop = lambda ir, violations: ir  # nothing to fix; deck is already hard-clean

    result = LoopController(noop, judge=judge, plateau_patience=2).run(build_gold_deck())
    assert result.status == "converged"
    assert result.iterations >= 4  # waited for the score to flatten, didn't stop at 0 hard
