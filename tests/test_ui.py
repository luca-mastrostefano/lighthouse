"""Verification: the offline demo run completes and emits events; the server serves the UI."""

from fastapi.testclient import TestClient

from lighthouse.agent import Orchestrator, build_finance_phases
from lighthouse.derive import finance_steps
from lighthouse.ir import DeckIR
from lighthouse.ui.demo import demo_components
from lighthouse.ui.server import app


def test_demo_run_completes_and_streams_events():
    events: list[dict] = []
    llm, provider = demo_components()
    steps = finance_steps(llm, provider, brief="EV thesis", data="", n_slides=4, observer=events.append)
    res = Orchestrator(build_finance_phases(steps), reviser=lambda ir, v: ir,
                       observer=events.append).run(DeckIR(title="EV"))

    assert res.status == "completed"
    assert {"phase_start", "delta", "research", "run_done"} <= {e["type"] for e in events}
    # the demo deck is grounded in a researched (live_data) figure
    snapshots = [e["ir"] for e in events if e.get("ir")]
    claims = snapshots[-1]["claims"]
    assert any(c["source_ref"] and c["source_ref"]["kind"] == "live_data" for c in claims)


def test_index_page_served_with_controls():
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200 and "Deep Research" in r.text
    assert "claude-haiku" in r.text and "claude-sonnet" in r.text  # model options present
    assert "Settings" in r.text and "Research breadth" in r.text  # settings modal present
    assert r.text.count('class="sm"') == 5  # per-step model selects: research, compose, critic, reviser, judge


def test_run_request_defaults_match_original_behavior():
    # the live WebSocket bridge is verified against a real uvicorn (TestClient's loop
    # lifecycle can't drive run_coroutine_threadsafe); here we cover request plumbing.
    from lighthouse.ui.server import RunRequest

    r = RunRequest(brief="x")
    assert r.model == "claude-opus-4-7"
    assert (r.seed_queries, r.needs_queries, r.searches_per_query) == (3, 5, 5)  # unchanged defaults
    assert r.critic_new_per_pass == 2  # convergence dial default
    assert (r.research_model, r.compose_model) == ("", "")  # per-step overrides default to base
    assert RunRequest(brief="x", model="claude-haiku-4-5-20251001").model.startswith("claude-haiku")


def test_per_step_models_route_to_the_right_steps():
    """The compose model reaches the compose step; research falls back to base."""
    from lighthouse.derive import finance_steps
    from lighthouse.llm import LLMClient
    from lighthouse.research import NullResearchProvider

    base = LLMClient(model="base", api_key="k")
    composer = LLMClient(model="composer", api_key="k")
    steps = finance_steps(base, NullResearchProvider(), brief="b", data="", n_slides=2,
                          compose_llm=composer)

    def captured_model(step):  # find the LLMClient the step (or a nested closure) captured
        for c in (step.__closure__ or ()):
            v = c.cell_contents
            if isinstance(v, LLMClient):
                return v.model
            if callable(v) and getattr(v, "__closure__", None):
                found = captured_model(v)
                if found:
                    return found
        return None

    assert captured_model(steps["compose"][0]) == "composer"   # compose_step
    assert captured_model(steps["research"][0]) == "base"      # research falls back to base
