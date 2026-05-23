"""FastAPI server streaming a live run to the browser over WebSocket.

POST /run starts a run on a worker thread; its observer pushes structured events onto the
event loop and broadcasts them to all connected sockets. New clients receive the current
run's history so they catch up mid-run. Set demo=true to replay an offline run (no key).

    uvicorn lighthouse.ui.server:app   # then open http://127.0.0.1:8000
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from lighthouse.agent import LLMCritic, LLMReviser, Orchestrator, build_finance_phases
from lighthouse.derive import finance_steps
from lighthouse.ir import DeckIR
from lighthouse.llm import LLMClient
from lighthouse.loop.judge import LLMJudge
from lighthouse.render import render_pptx
from lighthouse.research import AnthropicWebSearchProvider, NullResearchProvider
from lighthouse.runlog import fan_out, jsonl_logger
from lighthouse.verify import faithfulness
from lighthouse.ui.demo import demo_components

STATIC = Path(__file__).parent / "static"
RUNS_DIR = Path("runs")
app = FastAPI(title="Lighthouse Live")


class Hub:
    def __init__(self) -> None:
        self.connections: set[WebSocket] = set()
        self.history: list[dict] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.connections.add(ws)
        for event in self.history:  # replay so a late client catches up
            await ws.send_json(event)

    def disconnect(self, ws: WebSocket) -> None:
        self.connections.discard(ws)

    async def broadcast(self, event: dict) -> None:
        if event.get("type") == "run_started":
            self.history = []
        self.history.append(event)
        for ws in list(self.connections):
            try:
                await ws.send_json(event)
            except Exception:
                self.disconnect(ws)


hub = Hub()
# escalation decision gate: the worker thread blocks here until the user clicks a choice
DECISION = {"event": threading.Event(), "choice": "stop"}


class RunRequest(BaseModel):
    brief: str
    data: str = ""
    slides: int = 6
    title: str = "Investment Memo"
    max_fix: int = 8
    auto_continue: bool = False  # run unattended: accept unresolved blockers instead of pausing
    no_research: bool = False
    demo: bool = False
    model: str = "claude-opus-4-7"  # base model; per-step overrides below ("" = use base)
    # research settings (defaults match the original behavior)
    seed_queries: int = 3
    needs_queries: int = 5
    searches_per_query: int = 5
    critic_new_per_pass: int = 2  # new critic findings allowed per follow-up pass (convergence)
    # per-step model overrides (empty string -> use the base `model`)
    research_model: str = ""
    planner_model: str = ""
    claims_model: str = ""
    writer_model: str = ""
    critic_model: str = ""
    reviser_model: str = ""
    judge_model: str = ""


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


class Decision(BaseModel):
    choice: str  # "continue" | "retry" | "stop"


@app.post("/decision")
async def submit_decision(d: Decision) -> dict:
    DECISION["choice"] = d.choice
    DECISION["event"].set()  # unblocks the worker thread waiting on an escalation
    return {"ok": True}


@app.get("/deck/{name}")
def download_deck(name: str):
    path = (RUNS_DIR / name).resolve()
    if path.parent != RUNS_DIR.resolve() or path.suffix != ".pptx" or not path.exists():
        return {"error": "not found"}  # reject traversal / missing files
    return FileResponse(path, filename=name,
                        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation")


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket) -> None:
    await hub.connect(websocket)
    try:
        while True:
            await websocket.receive_text()  # keep the socket open; ignore inbound
    except WebSocketDisconnect:
        hub.disconnect(websocket)


@app.post("/run")
async def start_run(req: RunRequest) -> dict:
    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        asyncio.run_coroutine_threadsafe(hub.broadcast(event), loop)

    emit({"type": "run_started", "title": req.title, "demo": req.demo, "model": req.model})
    threading.Thread(target=_worker, args=(req, emit), daemon=True).start()
    return {"status": "started"}


def _worker(req: RunRequest, emit) -> None:
    RUNS_DIR.mkdir(exist_ok=True)
    stamp = int(time.time())
    log_path = RUNS_DIR / f"run-{stamp}.jsonl"
    observer = fan_out(emit, jsonl_logger(str(log_path)))  # broadcast live AND persist

    def decide(phase: str, blocking: list[dict]) -> str:
        """Pause on escalation: ask the UI and block this worker thread until the user picks."""
        if req.auto_continue:  # unattended: accept the unresolved blockers and keep going
            observer({"type": "auto_continue", "phase": phase, "blocking": blocking})
            return "continue"
        DECISION["choice"] = "stop"
        DECISION["event"].clear()
        observer({"type": "awaiting_decision", "phase": phase, "blocking": blocking})
        DECISION["event"].wait(timeout=1800)  # 30-min fallback -> stop, so it can't hang forever
        return DECISION["choice"]

    try:
        if req.demo:
            faithfulness.set_confirmer(None)  # regex-only offline
            llm, provider = demo_components()
            reviser, critic, judge = (lambda ir, v: ir), None, None
        else:
            cache: dict[str, LLMClient] = {}

            def client(model_override: str) -> LLMClient:  # one client per distinct model
                m = model_override or req.model
                if m not in cache:
                    cache[m] = LLMClient(model=m)
                return cache[m]

            research_llm = client(req.research_model)
            if not research_llm.has_credentials:  # all clients share the same key
                emit({"type": "error", "message": "ANTHROPIC_API_KEY is not set."})
                return
            planner_llm, claims_llm = client(req.planner_model), client(req.claims_model)
            writer_llm = client(req.writer_model)
            # adjudicate the parser's faithfulness false-positives (odd phrasing) with the claims model
            faithfulness.set_confirmer(faithfulness.llm_confirmer(claims_llm))
            provider = (NullResearchProvider() if req.no_research
                        else AnthropicWebSearchProvider(research_llm, max_uses=req.searches_per_query))
            reviser = LLMReviser(client(req.reviser_model), observer=observer)
            critic = LLMCritic(client(req.critic_model), max_new=req.critic_new_per_pass)
            judge = LLMJudge(client(req.judge_model))
            llm = research_llm  # base/default for finance_steps

        content_slides = max(2, req.slides - 1)  # req.slides is TOTAL; the renderer adds the cover
        steps = finance_steps(llm, provider, req.brief, req.data, content_slides, observer=observer,
                              seed_queries=req.seed_queries, needs_queries=req.needs_queries,
                              research_llm=(None if req.demo else research_llm),
                              planner_llm=(None if req.demo else planner_llm),
                              claims_llm=(None if req.demo else claims_llm),
                              writer_llm=(None if req.demo else writer_llm))
        result = Orchestrator(
            build_finance_phases(steps), reviser=reviser, critic=critic, judge=judge,
            max_fix_iterations=req.max_fix, observer=observer, decide=decide,
        ).run(DeckIR(title=req.title))

        # render the finished deck and tell the UI where to download it
        deck = RUNS_DIR / f"run-{stamp}.pptx"
        render_pptx(result.ir, str(deck))
        observer({"type": "rendered", "filename": deck.name, "status": result.status})
    except Exception as e:  # surface any failure to the dashboard instead of dying silently
        observer({"type": "error", "message": f"{type(e).__name__}: {e}"})
