"""Verification: a run emits a structured event stream (the live UI's data source)."""

from lighthouse.agent import Orchestrator, build_finance_phases
from lighthouse.derive import finance_steps
from lighthouse.ir import DeckIR
from tests.fixtures.fake_llm import FakeLLM
from tests.fixtures.fake_research import FakeResearchProvider
from tests.test_derive import (
    BLUEPRINT_OUT, CLAIMS_OUT, NARRATION_OUT, NEEDS_QUERIES, PLANNER_OUT, SEED_QUERIES)
from tests.test_research import PLANNER_OUT as MARKET_PLANNER  # noqa: F401  (kept for parity)


def test_run_emits_structured_events_with_ir_snapshots():
    from lighthouse.research import Document

    events: list[dict] = []
    writer = {"headline": "Sharper takeaway", "bullets": ["Point A.", "Point B."], "figure_claim_ids": []}
    fake = FakeLLM([SEED_QUERIES, BLUEPRINT_OUT, PLANNER_OUT, NARRATION_OUT,
                    NEEDS_QUERIES, CLAIMS_OUT, writer, writer])
    provider = FakeResearchProvider([Document(source_id="web1", kind="live_data",
                                              content="EV market EUR 5,000,000,000.", url="http://x")])
    steps = finance_steps(fake, provider, brief="Assess AcmeCo.",
                          data="FY23 EUR 120M, FY24 EUR 128M", n_slides=2, observer=events.append)

    res = Orchestrator(build_finance_phases(steps), reviser=lambda ir, v: ir,
                       observer=events.append).run(DeckIR(title="AcmeCo"))
    assert res.status == "completed"

    types = {e["type"] for e in events}
    assert {"phase_start", "delta", "checkpoint", "research", "run_done"} <= types
    # research event carries the fetched documents
    research = next(e for e in events if e["type"] == "research")
    assert research["docs"][0]["source_id"] == "web1" and research["queries"]
    # structural events carry an IR snapshot the UI renders (graph + ledger)
    delta = next(e for e in events if e["type"] == "delta")
    assert "nodes" in delta["ir"] and "claims" in delta["ir"]
    # the run_done event reports terminal status
    assert next(e for e in events if e["type"] == "run_done")["status"] == "completed"
    # checkpoints report which constraints were checked (so the UI can show pass/fail per check)
    cp = next(e for e in events if e["type"] == "checkpoint" and e["phase"] == "structure")
    assert "required_structure" in cp["checks"]
    # checkpoints also report what each check inspected (so the UI shows where each ran)
    exp = next(e for e in events if e["type"] == "checkpoint" and e["phase"] == "expand")
    assert "rev_fy24" in exp["scope"]["grounding"]  # grounding examined the claims
