"""Generation steps (compose-first front end of the agent).

Instead of building the deck piecewise (outline -> claims -> per-slide writer), one call
COMPOSES the whole deck at once -- titles, bullets, and grounded figures together -- the way a
single mind would, so the narrative coheres by construction. That draft is lowered into the
typed IR and then VERIFIED: the formal gate re-grounds every figure and checks the structure,
and the reviser repairs whatever fails. Research happens up front (seed) and again against the
draft (enrich), so the deck is composed from, and enriched with, real context.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from lighthouse.ir import ArgumentNode, Claim, DeckIR, Edge, SourceRef
from lighthouse.llm import LLMClient
from lighthouse.research import Document, ResearchProvider, SourceIndex

SEED_SYSTEM = """Given a deck brief, list up to {k} web-search queries that would help an
analyst structure and inform the deck (market context, competitors, financials, trends).
Return ONLY JSON: {{"queries": ["..."]}}."""

NEEDS_SYSTEM = """Given a deck's draft titles, list up to {k} specific factual questions whose
answers would strengthen or better ground it (market size, competitor figures, financial
metrics, benchmarks). Return ONLY JSON: {{"queries": ["..."]}}."""

COMPOSE_SYSTEM = """You are a managing director composing a complete {n_slides}-slide investment
deck in ONE pass, so the whole story coheres. From the brief and research, produce the entire
deck at once.

Narrative (the spine): slide 1 is the THESIS (the opening claim); the final slide is the
RECOMMENDATION/conclusion; include a Risks slide whose title contains the word "risks". Read
the slide titles top to bottom and they must narrate the analysis as it unfolds -- opening →
evidence → tension → conclusion -- each title an assertion that follows from the last.

Per slide return:
  - "title": a sharp assertion (the slide's takeaway), at most ~12 words, NO figures.
  - "role": thesis | section | point | recommendation.
  - "bullets": 3-5 short, COMPLETE sentences (each ~15 words, one idea) that develop the title.
  - "figures": the key quantitative figures for the slide. EACH must be grounded: copy a
    "source_span" verbatim from the RESEARCH that literally contains the value, with its
    "source_id". "value" is the full number in base units (write 128000000, not "128M");
    "unit" is the currency (EUR/USD) or "ratio" for percentages/growth (0.067 for 6.7%).
Any number you put in a bullet MUST also appear in that slide's figures -- never invent figures.
Return ONLY JSON: {{"deck_type": "...", "slides": [{{"title","role","bullets":[...],
"figures":[{{"metric","entity","period","value","unit","source_id","source_span"}}]}}]}}."""

COMPOSE_SCHEMA = {
    "type": "object",
    "properties": {
        "deck_type": {"type": "string"},
        "slides": {"type": "array", "items": {"type": "object", "properties": {
            "title": {"type": "string"},
            "role": {"type": "string"},
            "bullets": {"type": "array", "items": {"type": "string"}},
            "figures": {"type": "array", "items": {"type": "object", "properties": {
                "metric": {"type": "string"}, "entity": {"type": "string"},
                "period": {"type": "string"}, "value": {"type": "number"},
                "unit": {"type": "string"}, "source_id": {"type": "string"},
                "source_span": {"type": "string"}}, "required": ["metric", "value", "unit"]}},
        }, "required": ["title", "bullets"]}},
    },
    "required": ["deck_type", "slides"],
}

_ROLES = {"thesis", "section", "point", "recommendation"}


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
        for query in queries:  # show what's being searched up front; results stream in below
            observer({"type": "research_query", "phase": phase, "query": query})
    if not queries:
        return

    def _search(query: str):  # network-bound; best-effort so one failure doesn't sink the batch
        try:
            return provider.search(query)
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=len(queries)) as ex:  # queries are independent -> run concurrently
        results = list(ex.map(_search, queries))  # order preserved
    for query, docs in zip(queries, results):  # add to the index and emit on the main thread
        for doc in docs:
            index.add(doc)
        if observer is not None:
            observer({"type": "research", "phase": phase, "queries": [query],
                      "docs": _docs_payload(docs)})


def seed_research_step(provider: ResearchProvider, llm: LLMClient, brief: str,
                       index: SourceIndex, k: int = 3, observer=None):
    def step(ir: DeckIR) -> DeckIR:
        _run_queries(provider, llm, SEED_SYSTEM, brief, index, k, observer, "research")
        return ir

    return step


def needs_research_step(provider: ResearchProvider, llm: LLMClient, index: SourceIndex,
                        k: int = 5, observer=None):
    def step(ir: DeckIR) -> DeckIR:
        titles = "\n".join(f"- {n.text}" for n in ir.nodes if n.slide is not None) or "(draft)"
        _run_queries(provider, llm, NEEDS_SYSTEM, titles, index, k, observer, "enrich")
        return ir

    return step


def compose_step(llm: LLMClient, brief: str, index: SourceIndex, n_slides: int, observer=None):
    """Compose the WHOLE deck in one call, then lower it into the IR: each slide becomes a
    locked title node + evidence bullets + grounded claims, wired so the thesis and the
    recommendation are supported and nothing is orphaned. The gate verifies it afterwards."""
    def _compose(user: str) -> list[dict]:
        out = llm.complete_tool(COMPOSE_SYSTEM.format(n_slides=n_slides), user, COMPOSE_SCHEMA, max_tokens=16384)
        return [s for s in out.get("slides", []) if isinstance(s, dict)]

    def step(ir: DeckIR) -> DeckIR:
        research = index.corpus()
        user = f"BRIEF:\n{brief}" + (f"\n\nRESEARCH:\n{research}" if research else "")
        slides = _compose(user)
        if slides and len(slides) != n_slides:  # exact count required: one corrective re-compose
            prior = "; ".join((s.get("title") or "").strip() for s in slides)
            verb = "add" if len(slides) < n_slides else "merge or drop"
            slides = _compose(
                f"{user}\n\nYou returned {len(slides)} slides but EXACTLY {n_slides} are required."
                f" Your draft titles were: {prior}.\nReturn the FULL deck again with EXACTLY"
                f" {n_slides} slides -- {verb} slides so the narrative still flows, keeping slide 1"
                f" the thesis and the last slide the recommendation.") or slides
        leads: list[ArgumentNode] = []
        for i, s in enumerate(slides, start=1):
            role = s.get("role") if s.get("role") in _ROLES else "point"
            if i == 1:
                role = "thesis"
            elif i == len(slides):
                role = "recommendation"
            elif "risk" in (s.get("title") or "").lower():
                role = "section"  # a Risks section satisfies required_structure
            lead = ArgumentNode(id=f"n{i}", kind=role, text=(s.get("title") or f"Slide {i}").strip(),
                                slide=i, locked=True)
            ir.nodes.append(lead)
            leads.append(lead)
            for j, b in enumerate([b for b in s.get("bullets", []) if isinstance(b, str) and b.strip()][:5]):
                bid = f"n{i}_b{j}"
                ir.nodes.append(ArgumentNode(id=bid, kind="evidence", text=b.strip(), slide=i))
                ir.edges.append(Edge(src=bid, dst=lead.id, relation="supports"))
            for k, f in enumerate(s.get("figures", []) if isinstance(s.get("figures"), list) else []):
                if not isinstance(f, dict):
                    continue
                try:
                    value = float(f.get("value"))
                except (TypeError, ValueError):
                    continue
                ref = None
                if (f.get("source_span") or "").strip():
                    ref = SourceRef(source_id=f.get("source_id") or "research",
                                    span=f["source_span"], kind="live_data")
                cid = f"c{i}_{k}"
                ir.claims.append(Claim(id=cid, metric=f.get("metric") or "metric",
                                       entity=f.get("entity") or "subject", period=f.get("period") or "",
                                       value=value, unit=f.get("unit") or "", source_ref=ref))
                lead.claim_ids.append(cid)
        # wire the argument graph: thesis & recommendation are supported, nothing orphaned
        if leads:
            thesis, rec = leads[0], leads[-1]
            for L in leads[1:]:
                ir.edges.append(Edge(src=L.id, dst=thesis.id, relation="supports"))
            for L in leads[1:-1]:
                ir.edges.append(Edge(src=L.id, dst=rec.id, relation="supports"))
        if observer is not None:  # the 'ghost deck' -- the composed titles in order
            observer({"type": "narration", "phase": "compose",
                      "titles": [{"slide": L.slide, "title": L.text} for L in leads]})
        return ir

    return step


TIGHTEN_SYSTEM = """You are editing one line of a finance slide that is slightly too long to fit.
Rewrite it to AT MOST {limit} characters while preserving its meaning and tone. Keep every figure
EXACTLY as written (same numbers, units, %). Do not add new facts. Return ONLY JSON: {{"text": "..."}}."""


def fit_text_step(llm: LLMClient, observer=None):
    """Finalize step: any title/bullet longer than its render cap is rewritten SHORTER by the
    model (meaning + figures preserved), so the deck fits without the renderer truncating a
    sentence. Only over-cap lines cost a call; the deterministic render cap stays as backstop."""
    from lighthouse.render.slides import BULLET_LIMIT, TITLE_LIMIT, _TITLE_RANK

    def step(ir: DeckIR) -> DeckIR:
        by_slide: dict[int, list[ArgumentNode]] = {}
        for n in ir.nodes:
            if n.slide is not None:
                by_slide.setdefault(n.slide, []).append(n)
        title_ids = {max(ns, key=lambda n: _TITLE_RANK[n.kind]).id for ns in by_slide.values()}
        for n in ir.nodes:
            if n.slide is None:
                continue
            limit = TITLE_LIMIT if n.id in title_ids else BULLET_LIMIT
            for _ in range(2):  # at most two tightening passes per line
                if len(n.text.strip()) <= limit:
                    break
                try:
                    out = llm.complete_json(TIGHTEN_SYSTEM.format(limit=limit), n.text)
                except ValueError:
                    break
                shorter = (out.get("text") or "").strip()
                if not shorter or len(shorter) >= len(n.text):
                    break  # no progress -> leave the render cap to handle it
                n.text = shorter
        return ir

    return step


def finance_steps(llm: LLMClient, provider: ResearchProvider, brief: str, data: str,
                  n_slides: int, observer: Callable[[dict], None] | None = None,
                  seed_queries: int = 3, needs_queries: int = 5,
                  research_llm: LLMClient | None = None, compose_llm: LLMClient | None = None,
                  ) -> dict[str, list]:
    """Steps for the compose-first finance process, ready for `build_finance_phases`.

    The Source Index is created here, seeded with user data (authoritative), and shared across
    the steps. `research_llm`/`compose_llm` override the base `llm` per step (e.g. cheap
    research, a strong composer)."""
    research_llm = research_llm or llm
    compose_llm = compose_llm or llm
    index = SourceIndex()
    index.add_user_data(data)
    return {
        "research": [seed_research_step(provider, research_llm, brief, index, k=seed_queries, observer=observer)],
        "compose": [compose_step(compose_llm, brief, index, n_slides, observer=observer)],
        "enrich": [needs_research_step(provider, research_llm, index, k=needs_queries, observer=observer)],
        "verify": [],    # full gate + reviser repair (whole-deck checkpoint)
        "finalize": [fit_text_step(compose_llm, observer=observer)],  # tighten over-long lines, then final gate + judge polish
    }
