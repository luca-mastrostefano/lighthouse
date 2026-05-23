"""A small, internally-consistent gold DeckIR used across tests.

AcmeCo: revenue grew from EUR 120M (FY2023) to EUR 128M (FY2024), a 6.7% YoY
increase. Every quantitative claim is grounded; the derived growth claim is
arithmetically consistent with its inputs. Defect variants are built by mutating
copies of this deck in individual tests.
"""

from __future__ import annotations

from lighthouse.ir import ArgumentNode, Claim, DeckIR, Edge, SourceRef


def build_gold_deck() -> DeckIR:
    src = lambda sid, span: SourceRef(source_id=sid, span=span, kind="user_doc")

    claims = [
        Claim(
            id="rev_fy23",
            metric="revenue",
            entity="AcmeCo",
            period="FY2023",
            value=120_000_000,
            unit="EUR",
            source_ref=src("fy23_annual_report", "Total revenue: EUR 120.0M"),
        ),
        Claim(
            id="rev_fy24",
            metric="revenue",
            entity="AcmeCo",
            period="FY2024",
            value=128_000_000,
            unit="EUR",
            source_ref=src("fy24_annual_report", "Total revenue: EUR 128.0M"),
        ),
        Claim(
            id="rev_growth_fy24",
            metric="yoy_growth",
            entity="AcmeCo",
            period="FY2024",
            value=0.0667,  # (128 - 120) / 120
            unit="ratio",
            derived_from=["rev_fy24", "rev_fy23"],
        ),
    ]

    nodes = [
        ArgumentNode(
            id="thesis",
            kind="thesis",
            text="AcmeCo is on a durable growth trajectory.",
            slide=1,
        ),
        ArgumentNode(
            id="sec_financials",
            kind="section",
            text="Financial Performance",
            slide=2,
        ),
        ArgumentNode(
            id="pt_revenue",
            kind="point",
            text="Revenue grew 6.7% year over year.",
            slide=3,
            claim_ids=["rev_fy23", "rev_fy24", "rev_growth_fy24"],
        ),
        ArgumentNode(
            id="sec_risks",
            kind="section",
            text="Risks",
            slide=4,
        ),
        ArgumentNode(
            id="pt_risk",
            kind="point",
            text="Customer concentration is the key downside risk.",
            slide=4,
        ),
        ArgumentNode(
            id="rec",
            kind="recommendation",
            text="Continue investing in the core segment.",
            slide=5,
        ),
    ]

    edges = [
        Edge(src="pt_revenue", dst="sec_financials", relation="supports"),
        Edge(src="sec_financials", dst="thesis", relation="supports"),
        Edge(src="pt_risk", dst="sec_risks", relation="supports"),
        Edge(src="sec_risks", dst="thesis", relation="supports"),
        Edge(src="pt_revenue", dst="rec", relation="supports"),
    ]

    return DeckIR(title="AcmeCo Investment Memo", claims=claims, nodes=nodes, edges=edges)
