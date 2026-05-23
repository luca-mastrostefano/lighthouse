"""Verification for the phased agent process: predictable advance, incremental gating,
checkpoint repair, and escalation on non-convergence."""

from lighthouse.agent import Orchestrator, Phase, build_finance_phases
from lighthouse.ir import Claim, DeckIR, SourceRef
from lighthouse.verify import Violation, hard_count, run_all
from tests.fixtures.agent_steps import gold_steps
from tests.fixtures.gold import build_gold_deck

NOOP_REVISER = lambda ir, violations: ir


def _fresh() -> DeckIR:
    return DeckIR(title="AcmeCo Investment Memo")


def test_happy_path_completes_clean():
    orch = Orchestrator(build_finance_phases(gold_steps()), reviser=NOOP_REVISER)
    res = orch.run(_fresh())

    assert res.status == "completed"
    assert all(p.status == "passed" for p in res.phase_results)
    assert hard_count(run_all(res.ir)) == 0
    # the per-delta gate caught transient violations mid-build (e.g. unsupported thesis)...
    assert any(e.event == "delta" and e.hard > 0 for e in res.trace)
    # ...yet every checkpoint ended clean.
    assert all(e.hard == 0 for e in res.trace if e.event == "checkpoint")


def test_detail_runs_one_checkpoint_per_slide():
    orch = Orchestrator(build_finance_phases(gold_steps()), reviser=NOOP_REVISER)
    res = orch.run(_fresh())
    detail_checkpoints = [e for e in res.trace if e.phase == "detail" and e.event == "checkpoint"]
    assert len(detail_checkpoints) == 5


def test_incremental_gate_catches_contradiction_then_checkpoint_fixes_it():
    steps = gold_steps()

    def add_contradiction(ir):
        ir.claims.append(Claim(id="rev_fy24_alt", metric="revenue", entity="AcmeCo",
                               period="FY2024", value=139_000_000, unit="EUR",
                               source_ref=SourceRef(source_id="x", span="139M", kind="user_doc")))
        return ir

    steps["expand"].append(add_contradiction)

    def drop_contradiction(ir, violations):
        for v in violations:
            if v.constraint == "cross_slide_consistency":
                ids = v.location.split(" & ")
                order = {c.id: i for i, c in enumerate(ir.claims)}
                newest = max(ids, key=lambda cid: order[cid])  # revert the latest delta
                ir.claims = [c for c in ir.claims if c.id != newest]
        return ir

    res = Orchestrator(build_finance_phases(steps), reviser=drop_contradiction).run(_fresh())

    # caught the instant the bad claim was added...
    assert any(e.phase == "expand" and e.event == "delta" and e.hard > 0 for e in res.trace)
    # ...and the expand checkpoint repaired it; the run completed clean.
    assert res.status == "completed"
    assert hard_count(run_all(res.ir)) == 0


def test_detail_checkpoint_scopes_gate_to_its_own_slide():
    # a faithfulness failure on slide 3 must not block the (clean) slide 1 and 2 checkpoints
    deck = build_gold_deck()
    deck.claim("rev_fy24").value = 999_999_999  # breaks source_faithfulness on slide 3 only
    detail = Phase(name="detail", steps=[lambda ir: ir] * 5, constraints=None,
                   checkpoint_per_step=True)
    res = Orchestrator([detail], reviser=NOOP_REVISER, max_fix_iterations=1).run(deck)

    assert res.status == "escalated"
    # slides 1 & 2 pass untouched; only slide 3 (which owns the bad claim) escalates
    assert [p.status for p in res.phase_results] == ["passed", "passed", "escalated"]


def test_escalates_when_repair_does_not_converge():
    steps = gold_steps()
    steps["structure"] = [s for s in steps["structure"] if s.__name__ != "add_risks"]

    res = Orchestrator(build_finance_phases(steps), reviser=NOOP_REVISER).run(_fresh())

    assert res.status == "escalated"
    escalated = [p for p in res.phase_results if p.status == "escalated"]
    assert escalated and escalated[0].phase == "structure"
    assert any(v.constraint == "required_structure" for v in escalated[0].blocking)


def test_decide_continue_accepts_blockers_and_completes():
    critic = lambda ir, phase, prior=None: [Violation("critique", "hard", "thesis", "x", "")]
    res = Orchestrator(_one_clean_phase(), reviser=lambda ir, v: ir, critic=critic,
                       max_fix_iterations=2, decide=lambda p, b: "continue").run(DeckIR(title="x"))
    assert res.status == "completed" and res.phase_results[0].status == "passed"


def test_decide_stop_escalates():
    critic = lambda ir, phase, prior=None: [Violation("critique", "hard", "thesis", "x", "")]
    res = Orchestrator(_one_clean_phase(), reviser=lambda ir, v: ir, critic=critic,
                       max_fix_iterations=2, decide=lambda p, b: "stop").run(DeckIR(title="x"))
    assert res.status == "escalated"


def test_decide_retry_grants_more_attempts_then_completes():
    calls = {"n": 0}
    def decide(phase, blocking):
        calls["n"] += 1
        return "retry" if calls["n"] == 1 else "continue"
    critic = lambda ir, phase, prior=None: [Violation("critique", "hard", "thesis", "x", "")]
    res = Orchestrator(_one_clean_phase(), reviser=lambda ir, v: ir, critic=critic,
                       max_fix_iterations=1, decide=decide).run(DeckIR(title="x"))
    assert res.status == "completed" and calls["n"] == 2  # asked again after the extra batch


class _RampJudge:
    """Score climbs then flattens, modelling diminishing returns."""

    def __init__(self):
        self.calls = 0
        self._scores = [0.5, 0.65, 0.75, 0.85, 0.85, 0.85]

    def score(self, ir):
        s = self._scores[min(self.calls, len(self._scores) - 1)]
        self.calls += 1
        return s


def _quality_critic(ir, phase, prior=None):
    if phase == "finalize":  # only the polish handoff consults the critic here
        return [Violation("critique", "warn", "thesis", "sharpen the thesis", "make it quantitative")]
    return []


def _one_clean_phase():
    return [Phase(name="build", steps=[lambda ir: build_gold_deck()], constraints=[])]


def test_finalize_polish_continues_until_judge_plateaus():
    def text_reviser(ir, findings):
        ir = ir.model_copy(deep=True)
        for v in findings:
            if v.location == "thesis":
                ir.node("thesis").text = "AcmeCo will double EBITDA by FY27."
        return ir

    judge = _RampJudge()
    res = Orchestrator(_one_clean_phase(), reviser=text_reviser, critic=_quality_critic,
                       judge=judge).run(DeckIR(title="AcmeCo"))

    assert res.status == "completed"
    polish = [e for e in res.trace if e.event == "polish"]
    assert len(polish) >= 3  # kept improving past defect-free, didn't stop at hard==0
    assert judge.calls >= 4
    assert res.ir.node("thesis").text == "AcmeCo will double EBITDA by FY27."
    assert hard_count(run_all(res.ir)) == 0  # stayed clean throughout polish


def test_polish_discards_edits_that_would_regress_the_gate():
    def breaking_reviser(ir, findings):
        ir = ir.model_copy(deep=True)
        ir.claim("rev_fy24").value = 999  # would break faithfulness
        return ir

    res = Orchestrator(_one_clean_phase(), reviser=breaking_reviser, critic=_quality_critic,
                       judge=_RampJudge()).run(DeckIR(title="AcmeCo"))

    assert res.status == "completed"
    assert res.ir.claim("rev_fy24").value == 128_000_000  # regressive edit was rejected
    assert hard_count(run_all(res.ir)) == 0
    assert not [e for e in res.trace if e.event == "polish"]


def test_polish_runs_despite_a_preexisting_waived_hard_violation():
    # deck enters finalize already carrying a hard violation (earlier phase was force-continued);
    # polish must still improve narrative, discarding only edits that make the gate WORSE.
    deck = build_gold_deck()
    deck.claim("rev_fy24").value = 999  # pre-existing hard faithfulness violation

    def text_reviser(ir, findings):  # improves the thesis; never touches claims (no regression)
        ir = ir.model_copy(deep=True)
        for v in findings:
            if v.location == "thesis":
                ir.node("thesis").text = "AcmeCo will double EBITDA by FY27."
        return ir

    res = Orchestrator([Phase(name="build", steps=[lambda ir: deck.model_copy(deep=True)],
                              constraints=[])],
                       reviser=text_reviser, critic=_quality_critic, judge=_RampJudge()).run(DeckIR(title="x"))

    assert [e for e in res.trace if e.event == "polish"]  # polish ran (didn't break on round 1)
    assert res.ir.node("thesis").text == "AcmeCo will double EBITDA by FY27."  # narrative improved


def test_polish_rejects_an_edit_that_lowers_the_judge_score():
    # 0.62 -> a candidate scoring 0.52 must be discarded, not kept (polish never descends)
    class _DropJudge:
        def __init__(self):
            self.calls = 0

        def score(self, ir):
            self.calls += 1
            return 0.62 if self.calls == 1 else 0.52

    def worse_reviser(ir, findings):
        ir = ir.model_copy(deep=True)
        ir.node("thesis").text = "A worse thesis."  # clean edit, but the judge scores it lower
        return ir

    res = Orchestrator(_one_clean_phase(), reviser=worse_reviser, critic=_quality_critic,
                       judge=_DropJudge()).run(DeckIR(title="x"))

    assert not [e for e in res.trace if e.event == "polish"]      # nothing kept
    assert res.ir.node("thesis").text != "A worse thesis."        # the lowering edit was discarded


def test_polish_emits_judge_score_even_when_no_edit_is_kept():
    # the finalize chart was blank when polish couldn't improve; now every round is emitted
    def breaking_reviser(ir, findings):
        ir = ir.model_copy(deep=True)
        ir.claim("rev_fy24").value = 999  # regresses the gate -> edit discarded
        return ir

    events = []
    Orchestrator(_one_clean_phase(), reviser=breaking_reviser, critic=_quality_critic,
                 judge=_RampJudge(), observer=events.append).run(DeckIR(title="AcmeCo"))

    polish = [e for e in events if e["type"] == "polish"]
    assert len(polish) == 1 and polish[0]["kept"] is False  # scored, but nothing kept
    assert isinstance(polish[0]["judge"], float) and polish[0]["reason"]
