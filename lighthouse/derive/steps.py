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
recommendation must be on the receiving (dst) end — they are supported, never the source.
Keep node text concise and qualitative: state each point in words and do NOT embed specific
figures or percentages — those are captured separately as grounded claims in the next phase
(and rendered onto the slides from there)."""

CLAIMS_SYSTEM = """Extract EVERY quantitative figure in the source material as a claim --
market sizes, growth rates/CAGRs, margins, prices, volumes, market shares -- even if the
same figure already appears in a slide's text. Capturing all the deck's numbers in the
ledger is the goal; never return an empty list when the material contains figures.
Return ONLY JSON: {"claims": [{"id","metric","entity","period","value",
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

BLUEPRINT_SYSTEM = """You are a managing director scoping an investment deck. From the brief
(and research), decide the deck's TYPE -- e.g. investment memo, market scan, due diligence,
strategic review -- and propose its section ARCHITECTURE: an ordered list of sections, each
with a one-line purpose, forming a coherent finance narrative tailored to THIS brief (not a
generic template). Aim for about {n} sections to fit a ~{n_slides}-slide deck. Always include
a Risks section, and end with a recommendation/conclusion appropriate to the deck type.
Return ONLY JSON: {{"deck_type": "...", "sections": [{{"title": "...", "purpose": "..."}}]}}."""

BLUEPRINT_SCHEMA = {
    "type": "object",
    "properties": {
        "deck_type": {"type": "string"},
        "sections": {"type": "array", "items": {"type": "object", "properties": {
            "title": {"type": "string"}, "purpose": {"type": "string"}}, "required": ["title"]}},
    },
    "required": ["deck_type", "sections"],
}

WRITER_SYSTEM = """You are writing ONE slide of an investment deck. You are given the slide's
current skeleton point(s), the deck thesis, the grounded figures available for this slide, and
research context. Turn the skeleton into a finished slide:
  - "headline": a punchy slide headline -- newspaper-style, AT MOST ~12 words, with NO trailing
    period and NO specific figures or percentages (numbers belong to the figures). State the
    slide's single takeaway; never a sentence-long paragraph.
  - "bullets": 3-5 supporting points that connect into a coherent argument advancing the
    thesis. Each bullet is ONE concise sentence (~20 words, one idea) -- a slide bullet, NOT a
    paragraph; never pack multiple sentences or clauses into one. Use concrete figures, but ONLY values that
    appear in AVAILABLE FIGURES, quoted as written. NEVER introduce a number, percentage,
    range, or money amount that is not in AVAILABLE FIGURES (no remembered or invented
    figures). If a point needs a number you do not have, make it qualitatively.
  - "figure_claim_ids": the ids (from AVAILABLE FIGURES) of the numbers worth showing as a
    chart or callout card (in addition to any you cite in the bullets).
Every figure on the slide is verified against the ledger, so a number that is not in AVAILABLE
FIGURES will be rejected. Only reference figure ids that appear in AVAILABLE FIGURES.
Return ONLY JSON: {"headline": "...", "bullets": ["..."], "figure_claim_ids": ["..."]}."""

WRITER_SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "bullets": {"type": "array", "items": {"type": "string"}},
        "figure_claim_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["headline", "bullets"],
}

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


def blueprint_step(llm: LLMClient, brief: str, index: SourceIndex, n_slides: int,
                   blueprint: dict, observer=None):
    """Propose the deck's overall architecture from the brief before drafting it: classify the
    deck type and lay out a brief-tailored section arc. Stored (shared with the planner) and
    emitted so the UI can show the proposed structure."""
    def step(ir: DeckIR) -> DeckIR:
        research = index.corpus()
        base = f"BRIEF:\n{brief}" + (f"\n\nRESEARCH:\n{research}" if research else "")
        n_sec = max(3, min(8, round(n_slides / 3)))  # ~3 slides per section
        out = llm.complete_tool(BLUEPRINT_SYSTEM.format(n=n_sec, n_slides=n_slides), base, BLUEPRINT_SCHEMA)
        blueprint["deck_type"] = out.get("deck_type", "")
        blueprint["sections"] = [s for s in out.get("sections", []) if isinstance(s, dict)]
        if observer is not None:
            observer({"type": "blueprint", "phase": "structure",
                      "deck_type": blueprint["deck_type"], "sections": blueprint["sections"]})
        return ir

    return step


def planner_step(llm: LLMClient, brief: str, index: SourceIndex, n_slides: int = 8,
                 blueprint: dict | None = None):
    def step(ir: DeckIR) -> DeckIR:
        research = index.corpus()
        base = f"BRIEF:\n{brief}\n\nRESEARCH:\n{research}" if research else f"BRIEF:\n{brief}"
        arch = ""
        if blueprint and blueprint.get("sections"):  # follow the proposed architecture
            lines = "\n".join(f"- {s.get('title')}: {s.get('purpose', '')}" for s in blueprint["sections"])
            arch = (f"\n\nPROPOSED ARCHITECTURE ({blueprint.get('deck_type', 'deck')}) — build the "
                    f"outline to follow this section structure:\n{lines}")
        user = (f"{base}\n\nThe deck should be about {n_slides} slides — scale the number of "
                f"sections and supporting points to fill that, and set each node's \"slide\" to "
                f"a number from 1 to {n_slides}.{arch}")
        out = llm.complete_tool(PLANNER_SYSTEM, user, PLANNER_SCHEMA, max_tokens=8192)  # scales with slides
        ir.nodes += [ArgumentNode(**n) for n in out.get("nodes", []) if isinstance(n, dict)]
        ir.edges += [Edge(**e) for e in out.get("edges", []) if isinstance(e, dict)]
        return ir

    return step


def claims_step(llm: LLMClient, index: SourceIndex):
    def step(ir: DeckIR) -> DeckIR:
        outline = "\n".join(f"[{n.id}] {n.kind}: {n.text}" for n in ir.nodes)
        # a full ledger of every figure is a large payload -- give it room so the tool JSON
        # isn't truncated (truncation parses to {} and silently yields zero claims).
        out = llm.complete_tool(CLAIMS_SYSTEM, f"MATERIAL:\n{index.corpus()}\n\nOUTLINE:\n{outline}",
                                CLAIMS_SCHEMA, max_tokens=16384)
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


_LEAD_RANK = {"thesis": 5, "section": 4, "recommendation": 3, "point": 2, "evidence": 1}


def _headline(text: str, limit: int = 90) -> str:
    """Safety net for a runaway headline: keep the first sentence only, drop the trailing
    period, and hard-cap the length at a word boundary so it can never overflow the slide."""
    text = (text or "").strip().split(". ")[0].rstrip(".").strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "…"
    return text


def _bullet(text: str, limit: int = 150) -> str:
    """Keep a bullet to a single, slide-sized idea: first sentence only, hard-capped at a word
    boundary so a paragraph-length bullet can't run off the slide."""
    text = (text or "").strip().split(". ")[0].strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "…"
    return text


def _absorb_into(ir: DeckIR, drop_id: str, lead_id: str) -> None:
    """Remove a node but keep the graph connected: re-point its edges onto the slide's lead,
    so whatever it supported (or was supported by) still ties in -- no orphans, no broken
    promise/payoff. Self-loops and duplicates from the re-point are dropped."""
    seen: set[tuple] = set()
    edges = []
    for e in ir.edges:
        src = lead_id if e.src == drop_id else e.src
        dst = lead_id if e.dst == drop_id else e.dst
        if src != dst and (src, dst, e.relation) not in seen:
            seen.add((src, dst, e.relation))
            edges.append(Edge(src=src, dst=dst, relation=e.relation))
    ir.edges = edges
    ir.nodes = [n for n in ir.nodes if n.id != drop_id]


def slide_writer_step(llm: LLMClient, index: SourceIndex, slide_no: int):
    """Detail-phase writer: turn one slide's skeleton point(s) into a real slide -- a sharp
    headline, connected supporting bullets, and the ledger figures worth showing. The result
    is gated like everything else, and numbers stay in claims so the renderer can't invent any."""
    def step(ir: DeckIR) -> DeckIR:
        slide_nodes = [n for n in ir.nodes if n.slide == slide_no]
        if not slide_nodes:
            return ir
        lead = max(slide_nodes, key=lambda n: _LEAD_RANK.get(n.kind, 0))
        available = list(dict.fromkeys(cid for n in slide_nodes for cid in n.claim_ids))
        avail_set = set(available)
        thesis = next((n.text for n in ir.nodes if n.kind == "thesis"), "")
        figures = "\n".join(f"- {c.id}: {c.metric} {c.period} = {c.value} {c.unit}"
                            for c in ir.claims if c.id in avail_set) or "(none)"
        points = "\n".join(f"- {n.text}" for n in slide_nodes)
        user = (f"DECK THESIS: {thesis}\n\nSLIDE {slide_no} CURRENT POINT(S):\n{points}\n\n"
                f"AVAILABLE FIGURES (reference by id):\n{figures}\n\nRESEARCH:\n{index.corpus()}")
        out = llm.complete_tool(WRITER_SYSTEM, user, WRITER_SCHEMA, max_tokens=2048)

        for n in [n for n in slide_nodes if n.id != lead.id]:  # fold old points into the lead
            _absorb_into(ir, n.id, lead.id)
        if lead.kind != "section":  # keep section-divider titles -- they're structural
            lead.text = _headline(out.get("headline", "")) or lead.text
        chosen = [cid for cid in out.get("figure_claim_ids", []) if cid in avail_set]
        lead.claim_ids = list(dict.fromkeys(chosen)) or available[:3]  # don't drop the figures
        bullets = [_bullet(b) for b in out.get("bullets", []) if isinstance(b, str) and b.strip()][:5]
        for i, text in enumerate(b for b in bullets if b):
            bid = f"s{slide_no}_b{i}"
            ir.nodes.append(ArgumentNode(id=bid, kind="evidence", text=text, slide=slide_no))
            ir.edges.append(Edge(src=bid, dst=lead.id, relation="supports"))
        return ir

    return step


def finance_steps(llm: LLMClient, provider: ResearchProvider, brief: str, data: str,
                  n_slides: int, observer: Callable[[dict], None] | None = None,
                  seed_queries: int = 3, needs_queries: int = 5,
                  research_llm: LLMClient | None = None, planner_llm: LLMClient | None = None,
                  claims_llm: LLMClient | None = None, writer_llm: LLMClient | None = None,
                  ) -> dict[str, list]:
    """Steps for the standard finance process, ready for `build_finance_phases`.

    The Source Index is created here, seeded with user data (authoritative), and shared
    across the steps via closure. `observer` streams research events to the live UI;
    `seed_queries`/`needs_queries` set how many queries each research phase issues. Each
    step can run a different model -- pass `research_llm`/`planner_llm`/`claims_llm`/`writer_llm`
    to override the base `llm` (e.g. cheap research, stronger claim extraction/writing)."""
    research_llm = research_llm or llm
    planner_llm = planner_llm or llm
    claims_llm = claims_llm or llm
    writer_llm = writer_llm or llm
    index = SourceIndex()
    index.add_user_data(data)
    blueprint: dict = {}  # the proposed architecture, shared from blueprint_step to planner_step
    return {
        "intake": [seed_research_step(provider, research_llm, brief, index, k=seed_queries, observer=observer)],
        "structure": [blueprint_step(planner_llm, brief, index, n_slides, blueprint, observer=observer),
                      planner_step(planner_llm, brief, index, n_slides, blueprint)],
        "expand": [needs_research_step(provider, research_llm, index, k=needs_queries, observer=observer),
                   claims_step(claims_llm, index)],
        # one writer per slide -> each closes (and is gated as) a real, detailed slide
        "detail": [slide_writer_step(writer_llm, index, i) for i in range(1, n_slides + 1)],
        "finalize": [],
    }
