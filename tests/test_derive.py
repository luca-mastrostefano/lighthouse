"""Verification: generated IR (brief+data -> structure+claims) runs the full process clean."""

from lighthouse.agent import Orchestrator, build_finance_phases
from lighthouse.derive import finance_steps
from lighthouse.ir import DeckIR
from lighthouse.render import build_slides
from lighthouse.verify import hard_count, run_all
from tests.fixtures.fake_llm import FakeLLM
from tests.fixtures.fake_research import FakeResearchProvider

SEED_QUERIES = {"queries": ["AcmeCo market overview"]}
NEEDS_QUERIES = {"queries": ["AcmeCo revenue FY2024"]}

BLUEPRINT_OUT = {"deck_type": "investment memo", "sections": [
    {"title": "Financial Performance", "purpose": "revenue and growth"},
    {"title": "Risks", "purpose": "key downside risks"},
]}

NARRATION_OUT = {"titles": [  # rewrites each slide's lead title into the narrating sequence
    {"slide": 1, "title": "AcmeCo is a durable compounder"},
    {"slide": 2, "title": "Financials show steady growth"},
    {"slide": 3, "title": "Revenue compounds steadily"},
    {"slide": 4, "title": "Concentration risks temper the case"},
    {"slide": 5, "title": "Keep investing in the core"},
]}

PLANNER_OUT = {
    "nodes": [
        {"id": "thesis", "kind": "thesis", "text": "AcmeCo is on a durable growth trajectory.", "slide": 1},
        {"id": "sec_financials", "kind": "section", "text": "Financial Performance", "slide": 2},
        {"id": "pt_revenue", "kind": "point", "text": "Revenue grew 6.7% YoY.", "slide": 3},
        {"id": "sec_risks", "kind": "section", "text": "Risks", "slide": 4},
        {"id": "pt_risk", "kind": "point", "text": "Customer concentration is the key risk.", "slide": 4},
        {"id": "rec", "kind": "recommendation", "text": "Continue investing in the core segment.", "slide": 5},
    ],
    "edges": [
        {"src": "pt_revenue", "dst": "sec_financials", "relation": "supports"},
        {"src": "sec_financials", "dst": "thesis", "relation": "supports"},
        {"src": "pt_risk", "dst": "sec_risks", "relation": "supports"},
        {"src": "sec_risks", "dst": "thesis", "relation": "supports"},
        {"src": "pt_revenue", "dst": "rec", "relation": "supports"},
    ],
}

CLAIMS_OUT = {
    "claims": [
        {"id": "rev_fy23", "metric": "revenue", "entity": "AcmeCo", "period": "FY2023",
         "value": 120_000_000, "unit": "EUR",
         "source_ref": {"source_id": "fy23", "span": "EUR 120M", "kind": "user_doc"},
         "attach_to": "pt_revenue"},
        {"id": "rev_fy24", "metric": "revenue", "entity": "AcmeCo", "period": "FY2024",
         "value": 128_000_000, "unit": "EUR",
         "source_ref": {"source_id": "fy24", "span": "EUR 128M", "kind": "user_doc"},
         "attach_to": "pt_revenue"},
        {"id": "rev_growth_fy24", "metric": "yoy_growth", "entity": "AcmeCo", "period": "FY2024",
         "value": 0.0667, "unit": "ratio", "source_ref": None,
         "derived_from": ["rev_fy24", "rev_fy23"], "attach_to": "pt_revenue"},
    ]
}


def _writer(*figure_ids):
    return {"figure_claim_ids": list(figure_ids),
            "bullets": ["A first supporting point.", "A second connected point."]}


def test_generated_deck_runs_process_to_clean_completion():
    # call order: seed, blueprint, planner, narration, needs, claims, then 1 writer per slide (5)
    writers = [_writer(), _writer(), _writer("rev_fy24", "rev_fy23", "rev_growth_fy24"),
               _writer(), _writer()]
    fake = FakeLLM([SEED_QUERIES, BLUEPRINT_OUT, PLANNER_OUT, NARRATION_OUT,
                    NEEDS_QUERIES, CLAIMS_OUT, *writers])
    provider = FakeResearchProvider()  # no extra docs; claims ground in user data
    steps = finance_steps(fake, provider, brief="Assess AcmeCo for investment.",
                          data="FY23 EUR 120M, FY24 EUR 128M", n_slides=5)

    res = Orchestrator(build_finance_phases(steps), reviser=lambda ir, v: ir).run(DeckIR(title="AcmeCo"))

    assert res.status == "completed"
    assert hard_count(run_all(res.ir)) == 0
    assert len(fake.calls) == 11  # seed, blueprint, planner, narration, needs, claims, + 5 writers
    assert provider.queries  # research steps actually ran
    # narration set the slide title; the writer keeps it and adds evidence + figures beneath
    rev = res.ir.node("pt_revenue")
    assert rev.text == "Revenue compounds steadily"  # the narration-authored title, kept by the writer
    assert sum(1 for n in res.ir.nodes if n.kind == "evidence" and n.slide == 3) == 2
    # the generated ledger still flows through to renderable, ledger-tied slides
    figs = [f for s in build_slides(res.ir) for f in s.figures]
    assert {f.claim_id for f in figs} == {"rev_fy23", "rev_fy24", "rev_growth_fy24"}
