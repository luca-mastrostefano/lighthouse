"""Verification: a run emits a structured event stream (the live UI's data source)."""

from lighthouse.agent import Orchestrator, build_finance_phases
from lighthouse.derive import finance_steps
from lighthouse.ir import DeckIR
from tests.fixtures.fake_llm import FakeLLM
from tests.fixtures.fake_research import FakeResearchProvider
from tests.test_derive import COMPOSE_OUT, NEEDS_QUERIES, SEED_QUERIES


def test_run_emits_structured_events_with_ir_snapshots():
    from lighthouse.research import Document

    events: list[dict] = []
    fake = FakeLLM([SEED_QUERIES, COMPOSE_OUT, NEEDS_QUERIES])  # seed, compose, enrich
    provider = FakeResearchProvider([Document(source_id="web1", kind="live_data",
                                              content="EV market EUR 5,000,000,000.", url="http://x")])
    steps = finance_steps(fake, provider, brief="Assess AcmeCo.",
                          data="FY23 EUR 120M, FY24 EUR 128M", n_slides=5, observer=events.append)

    res = Orchestrator(build_finance_phases(steps), reviser=lambda ir, v: ir,
                       observer=events.append).run(DeckIR(title="AcmeCo"))
    assert res.status == "completed"

    types = {e["type"] for e in events}
    assert {"phase_start", "delta", "checkpoint", "research", "run_done", "narration"} <= types
    # research event carries the fetched documents
    research = next(e for e in events if e["type"] == "research")
    assert research["docs"][0]["source_id"] == "web1" and research["queries"]
    # structural events carry an IR snapshot the UI renders (graph + ledger)
    delta = next(e for e in events if e["type"] == "delta")
    assert "nodes" in delta["ir"] and "claims" in delta["ir"]
    # the run_done event reports terminal status
    assert next(e for e in events if e["type"] == "run_done")["status"] == "completed"
    # the whole-deck verify checkpoint reports which constraints ran and what each inspected
    cp = next(e for e in events if e["type"] == "checkpoint" and e["phase"] == "verify")
    assert "required_structure" in cp["checks"]
    assert cp["scope"]["grounding"]  # grounding examined the composed claims
