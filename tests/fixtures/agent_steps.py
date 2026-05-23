"""Deterministic step functions that build the gold deck phase by phase.

These stand in for the LLM-backed steps in tests: each is one unit of work (a delta)
the orchestrator gates. Structure is intentionally split across several steps so the
per-delta gate sees -- and the trace records -- transient violations that resolve by
the phase checkpoint (e.g. a thesis that is briefly unsupported mid-build).
"""

from __future__ import annotations

from lighthouse.ir import ArgumentNode, Claim, DeckIR, Edge, SourceRef


def _src(sid: str, span: str) -> SourceRef:
    return SourceRef(source_id=sid, span=span, kind="user_doc")


# --- structure ----------------------------------------------------------------------
def add_core(ir: DeckIR) -> DeckIR:
    ir.nodes += [
        ArgumentNode(id="thesis", kind="thesis", text="AcmeCo is on a durable growth trajectory.", slide=1),
        ArgumentNode(id="sec_financials", kind="section", text="Financial Performance", slide=2),
        ArgumentNode(id="pt_revenue", kind="point", text="Revenue grew year over year.", slide=3),
    ]
    ir.edges += [
        Edge(src="pt_revenue", dst="sec_financials", relation="supports"),
        Edge(src="sec_financials", dst="thesis", relation="supports"),
    ]
    return ir


def add_risks(ir: DeckIR) -> DeckIR:
    ir.nodes += [
        ArgumentNode(id="sec_risks", kind="section", text="Risks", slide=4),
        ArgumentNode(id="pt_risk", kind="point", text="Customer concentration is the key downside risk.", slide=4),
    ]
    ir.edges += [
        Edge(src="pt_risk", dst="sec_risks", relation="supports"),
        Edge(src="sec_risks", dst="thesis", relation="supports"),
    ]
    return ir


def add_recommendation(ir: DeckIR) -> DeckIR:
    ir.nodes.append(
        ArgumentNode(id="rec", kind="recommendation", text="Continue investing in the core segment.", slide=5)
    )
    ir.edges.append(Edge(src="pt_revenue", dst="rec", relation="supports"))
    return ir


# --- expand -------------------------------------------------------------------------
def add_rev_fy23(ir: DeckIR) -> DeckIR:
    ir.claims.append(Claim(id="rev_fy23", metric="revenue", entity="AcmeCo", period="FY2023",
                           value=120_000_000, unit="EUR", source_ref=_src("fy23", "EUR 120.0M")))
    ir.node("pt_revenue").claim_ids.append("rev_fy23")
    return ir


def add_rev_fy24(ir: DeckIR) -> DeckIR:
    ir.claims.append(Claim(id="rev_fy24", metric="revenue", entity="AcmeCo", period="FY2024",
                           value=128_000_000, unit="EUR", source_ref=_src("fy24", "EUR 128.0M")))
    ir.node("pt_revenue").claim_ids.append("rev_fy24")
    return ir


def add_growth(ir: DeckIR) -> DeckIR:
    ir.claims.append(Claim(id="rev_growth_fy24", metric="yoy_growth", entity="AcmeCo",
                           period="FY2024", value=0.0667, unit="ratio",
                           derived_from=["rev_fy24", "rev_fy23"]))
    ir.node("pt_revenue").claim_ids.append("rev_growth_fy24")
    return ir


def _close_slide(ir: DeckIR) -> DeckIR:
    return ir  # prose already lives on the nodes; closing is the per-slide checkpoint


def gold_steps() -> dict[str, list]:
    # compose-first: the whole deck is built in the compose phase, then verified
    return {
        "research": [lambda ir: ir],
        "compose": [add_core, add_risks, add_recommendation, add_rev_fy23, add_rev_fy24, add_growth],
        "enrich": [lambda ir: ir],
        "verify": [],
        "finalize": [],
    }
