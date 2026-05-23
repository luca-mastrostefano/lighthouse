"""Turn the event stream into durable, chronological logs.

The orchestrator already emits ordered events; these are just observers that persist or
format them. `jsonl_logger` writes one full event per line (replayable -- the IR snapshots
are kept), while `format_event` renders a concise human-readable line for a console or text
log. `fan_out` lets a run feed several observers at once (file + websocket + console).
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Callable

Observer = Callable[[dict], None]


def fan_out(*observers: Observer | None) -> Observer:
    """Compose observers into one (Nones ignored)."""
    live = [o for o in observers if o is not None]

    def emit(event: dict) -> None:
        for o in live:
            o(event)

    return emit


def jsonl_logger(path: str) -> Observer:
    """Append each event (with a timestamp) as one JSON line; closes on the true last
    event (`rendered`/`error`, which follow `run_done`)."""
    f = open(path, "a")

    def emit(event: dict) -> None:
        if f.closed:
            return
        f.write(json.dumps({"ts": time.time(), **event}) + "\n")
        f.flush()
        if event.get("type") in ("rendered", "error"):
            f.close()

    return emit


def _hard(items: list[dict]) -> int:
    return sum(1 for x in items if x.get("severity") == "hard")


def format_event(event: dict) -> str:
    """One concise, human-readable chronological line for an event."""
    ts = datetime.now().strftime("%H:%M:%S")
    t, ph = event.get("type", ""), event.get("phase", "")
    if t == "run_started":
        model = " [demo]" if event.get("demo") else f" ({event.get('model', '')})"
        body = f"run started: {event.get('title', '')}{model}"
    elif t == "phase_start":
        body = f"phase ▸ {ph}"
    elif t == "research_start":
        body = f"research[{ph}]: {len(event.get('queries', []))} queries planned"
    elif t == "research_query":
        body = f"research[{ph}]: searching '{event.get('query', '')}'"
    elif t == "research":
        body = f"research[{ph}]: {len(event.get('docs', []))} docs returned"
    elif t == "delta":
        v = event.get("violations", [])
        body = f"delta[{ph}]: {len(v)} violation(s), {_hard(v)} hard"
    elif t == "checkpoint":
        g, f = event.get("gate", []), event.get("findings", [])
        body = f"checkpoint[{ph}] try {event.get('attempt', 0)}: {len(g)} gate + {len(f)} finding(s), {_hard(g + f)} blocking"
    elif t == "patch":
        ops = event.get("ops", [])
        body = "patch: " + (", ".join(f"{o['op']}({o['target']})" for o in ops) or "no-op")
    elif t == "fix":
        body = f"fix[{ph}]: repaired {len(event.get('fixed', []))} blocker(s)"
    elif t == "polish":
        body = f"polish: judge={event.get('judge', 0):.2f}"
    elif t == "escalate":
        body = f"escalate[{ph}]: {len(event.get('blocking', []))} unresolved blocker(s)"
    elif t == "rendered":
        body = f"rendered: {event.get('filename', '')}"
    elif t == "run_done":
        body = f"run done: {event.get('status', '')}"
    elif t == "error":
        body = f"error: {event.get('message', '')}"
    else:
        body = t
    return f"[{ts}] {body}"


def console_logger() -> Observer:
    return lambda event: print(format_event(event))
