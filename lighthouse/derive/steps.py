"""Generation steps: turn a brief + researched data into IR (the front end of the agent).

The Source Index is shared mutable state the steps read and write:
  - seed_research  (intake)    : research the topic to inform how the deck is structured
  - planner        (structure) : outline from brief + research digest
  - needs_research (expand)    : derive the deck's information needs and go fetch them
  - claims         (expand)    : extract grounded claims from the enriched corpus

Each step emits typed IR; the orchestrator gates whatever they produce, so a hallucinated
figure or an ungrounded claim is caught at the next checkpoint rather than shipped.
"""

from __future__ import annotations

from typing import Callable

from lighthouse.ir import ArgumentNode, Claim, DeckIR, Edge
from lighthouse.llm import LLMClient
from lighthouse.research import Document, ResearchProvider, SourceIndex

SEED_SYSTEM = """Given a deck brief, list up to {k} web-search queries that would help an
analyst structure and inform the deck (market context, competitors, financials, trends).
Return ONLY JSON: {{"queries": ["..."]}}."""

NEEDS_SYSTEM = """Given a deck outline, list up to {k} specific factual questions that must
be answered with external data to complete it (market size, competitor figures, financial
metrics, benchmarks). Return ONLY JSON: {{"queries": ["..."]}}."""

PLANNER_SYSTEM = """Plan an investment-deck outline for the brief, using the research as
supporting context. Return ONLY JSON: {"nodes": [{"id","kind","text","slide"}],
"edges": [{"src","dst","relation"}]}. kind is thesis|section|point|evidence|recommendation.
Include a thesis, the sections a finance audience expects (including Risks), supporting
points, and a recommendation, all connected so nothing is orphaned.
EDGE DIRECTION (important): an edge {"src","dst","relation":"supports"} means src SUPPORTS
dst — point it FROM the supporting item TO what it supports. So: each point → its section,
each section → the thesis, and the key points → the recommendation. The thesis and the
recommendation must be on the receiving (dst) end — they are supported, never the source."""

CLAIMS_SYSTEM = """Extract the grounded quantitative claims the outline needs from the
source material. Return ONLY JSON: {"claims": [{"id","metric","entity","period","value",
"unit","source_ref":{"source_id","span","kind"},"derived_from":[],"attach_to"}]}.
Conventions (follow exactly):
  - "value" is the FULL number in base units: write 128000000, never 128 or "128M".
  - "unit" is the base currency (e.g. EUR/USD) for money, or "ratio" for growth/margins.
  - A measured figure must cite a source: "source_ref" with the source_id from the material
    (kind user_doc|live_data) and a "span" copied verbatim that literally contains the number.
  - A computed figure (e.g. YoY growth, a margin) must instead set "derived_from" to the
    input claim ids ([current, prior] for growth), store the result as a decimal ratio
    (0.0667 for 6.67%), and OMIT source_ref. Never cite a formula as a source.
  - "attach_to" is the node id the claim supports."""

PLANNER_SCHEMA = {
    "type": "object",
    "properties": {
        "nodes": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "kind": {"type": "string"},
            "text": {"type": "string"}, "slide": {"type": ["integer", "null"]},
        }, "required": ["id", "kind", "text"]}},
        "edges": {"type": "array", "items": {"type": "object", "properties": {
            "src": {"type": "string"}, "dst": {"type": "string"},
            "relation": {"type": "string"},
        }, "required": ["src", "dst", "relation"]}},
    },
    "required": ["nodes", "edges"],
}

CLAIMS_SCHEMA = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "string"}, "metric": {"type": "string"}, "entity": {"type": "string"},
        "period": {"type": "string"}, "value": {"type": "number"}, "unit": {"type": "string"},
        "source_ref": {"type": ["object", "null"], "properties": {
            "source_id": {"type": "string"}, "span": {"type": "string"}, "kind": {"type": "string"}}},
        "derived_from": {"type": "array", "items": {"type": "string"}},
        "attach_to": {"type": "string"},
    }, "required": ["id", "metric", "entity", "period", "value", "unit", "attach_to"]}}},
    "required": ["claims"],
}


def _docs_payload(docs: list[Document]) -> list[dict]:
    return [{"source_id": d.source_id, "url": d.url, "title": d.title, "content": d.content}
            for d in docs]


def _run_queries(provider: ResearchProvider, llm: LLMClient, system: str, prompt: str,
                 index: SourceIndex, k: int, observer=None, phase: str = "") -> None:
    try:
        out = llm.complete_json(system.format(k=k), prompt)
    except ValueError:
        out = {}  # research is best-effort; skip cleanly if no usable queries came back
    queries = out.get("queries", [])
    queries = queries[:k] if isinstance(queries, list) else []
    if observer is not None:
        observer({"type": "research_start", "phase": phase, "queries": queries})
    for query in queries:  # emit per query so the UI shows live progress, not a silent gap
        if observer is not None:
            observer({"type": "research_query", "phase": phase, "query": query})
        docs = provider.search(query)
        for doc in docs:
            index.add(doc)
        if observer is not None:
            observer({"type": "research", "phase": phase, "queries": [query],
                      "docs": _docs_payload(docs)})


def seed_research_step(provider: ResearchProvider, llm: LLMClient, brief: str,
                       index: SourceIndex, k: int = 3, observer=None):
    def step(ir: DeckIR) -> DeckIR:
        _run_queries(provider, llm, SEED_SYSTEM, brief, index, k, observer, "intake")
        return ir

    return step


def needs_research_step(provider: ResearchProvider, llm: LLMClient, index: SourceIndex,
                        k: int = 5, observer=None):
    def step(ir: DeckIR) -> DeckIR:
        outline = "\n".join(f"[{n.id}] {n.kind}: {n.text}" for n in ir.nodes)
        _run_queries(provider, llm, NEEDS_SYSTEM, outline, index, k, observer, "expand")
        return ir

    return step


def planner_step(llm: LLMClient, brief: str, index: SourceIndex):
    def step(ir: DeckIR) -> DeckIR:
        research = index.corpus()
        user = f"BRIEF:\n{brief}\n\nRESEARCH:\n{research}" if research else f"BRIEF:\n{brief}"
        out = llm.complete_tool(PLANNER_SYSTEM, user, PLANNER_SCHEMA)
        ir.nodes += [ArgumentNode(**n) for n in out.get("nodes", []) if isinstance(n, dict)]
        ir.edges += [Edge(**e) for e in out.get("edges", []) if isinstance(e, dict)]
        return ir

    return step


def claims_step(llm: LLMClient, index: SourceIndex):
    def step(ir: DeckIR) -> DeckIR:
        outline = "\n".join(f"[{n.id}] {n.kind}: {n.text}" for n in ir.nodes)
        out = llm.complete_tool(CLAIMS_SYSTEM, f"MATERIAL:\n{index.corpus()}\n\nOUTLINE:\n{outline}", CLAIMS_SCHEMA)
        for raw in out.get("claims", []):
            if not isinstance(raw, dict):
                continue
            attach = raw.pop("attach_to", None)
            claim = Claim(**raw)
            ir.claims.append(claim)
            if attach:
                ir.node(attach).claim_ids.append(claim.id)
        return ir

    return step


def finance_steps(llm: LLMClient, provider: ResearchProvider, brief: str, data: str,
                  n_slides: int, observer: Callable[[dict], None] | None = None,
                  seed_queries: int = 3, needs_queries: int = 5,
                  research_llm: LLMClient | None = None, planner_llm: LLMClient | None = None,
                  claims_llm: LLMClient | None = None) -> dict[str, list]:
    """Steps for the standard finance process, ready for `build_finance_phases`.

    The Source Index is created here, seeded with user data (authoritative), and shared
    across the steps via closure. `observer` streams research events to the live UI;
    `seed_queries`/`needs_queries` set how many queries each research phase issues. Each
    step can run a different model -- pass `research_llm`/`planner_llm`/`claims_llm` to
    override the base `llm` (e.g. cheap research, stronger claim extraction)."""
    research_llm = research_llm or llm
    planner_llm = planner_llm or llm
    claims_llm = claims_llm or llm
    index = SourceIndex()
    index.add_user_data(data)
    return {
        "intake": [seed_research_step(provider, research_llm, brief, index, k=seed_queries, observer=observer)],
        "structure": [planner_step(planner_llm, brief, index)],
        "expand": [needs_research_step(provider, research_llm, index, k=needs_queries, observer=observer),
                   claims_step(claims_llm, index)],
        "detail": [lambda ir: ir] * n_slides,  # one checkpoint per slide
        "finalize": [],
    }
