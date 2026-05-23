"""Verification: chronological run logging (JSONL persistence + readable formatting)."""

import json

from lighthouse.runlog import console_logger, fan_out, format_event, jsonl_logger


def test_format_event_is_human_readable():
    assert "run started" in format_event({"type": "run_started", "title": "EV"})
    assert "research[intake]" in format_event(
        {"type": "research", "phase": "intake", "queries": ["a"], "docs": [{}, {}]})
    line = format_event({"type": "checkpoint", "phase": "structure", "attempt": 1,
                         "gate": [{"severity": "hard"}], "findings": [{"severity": "warn"}]})
    assert "checkpoint[structure]" in line and "1 blocking" in line  # only the hard one blocks


def test_jsonl_logger_persists_full_events_in_order(tmp_path):
    path = tmp_path / "run.jsonl"
    log = jsonl_logger(str(path))
    log({"type": "phase_start", "phase": "intake"})
    log({"type": "run_done", "status": "completed"})  # terminal -> closes the file

    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["type"] == "phase_start" and "ts" in first
    assert json.loads(lines[1])["status"] == "completed"


def test_fan_out_feeds_every_observer():
    a, b = [], []
    fan_out(a.append, b.append, None)({"type": "x"})  # None is ignored
    assert a == b == [{"type": "x"}]


def test_full_run_produces_a_chronological_log(tmp_path):
    """End-to-end: a demo run's events serialize to a readable, ordered log."""
    from lighthouse.agent import Orchestrator, build_finance_phases
    from lighthouse.derive import finance_steps
    from lighthouse.ir import DeckIR
    from lighthouse.ui.demo import demo_components

    path = tmp_path / "run.jsonl"
    llm, provider = demo_components()
    observer = fan_out(jsonl_logger(str(path)))
    steps = finance_steps(llm, provider, brief="EV", data="", n_slides=2, observer=observer)
    Orchestrator(build_finance_phases(steps), reviser=lambda ir, v: ir, observer=observer).run(DeckIR(title="EV"))

    events = [json.loads(l) for l in path.read_text().strip().splitlines()]
    assert events[0]["type"] == "phase_start" and events[-1]["type"] == "run_done"
    rendered = [format_event(e) for e in events]
    assert any("research" in r for r in rendered) and any("run done: completed" in r for r in rendered)
