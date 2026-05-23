"""Verification: a composed deck (brief+data -> whole deck) runs the process clean."""

from lighthouse.agent import Orchestrator, build_finance_phases
from lighthouse.derive import finance_steps, fit_text_step
from lighthouse.ir import ArgumentNode, DeckIR
from lighthouse.render import build_slides
from lighthouse.verify import hard_count, run_all
from tests.fixtures.fake_llm import FakeLLM
from tests.fixtures.fake_research import FakeResearchProvider

SEED_QUERIES = {"queries": ["AcmeCo market overview"]}
NEEDS_QUERIES = {"queries": ["AcmeCo revenue FY2024"]}

# the whole deck, composed in one call, with figures grounded against the user data
COMPOSE_OUT = {"deck_type": "investment memo", "slides": [
    {"title": "AcmeCo is a durable compounder", "role": "thesis",
     "bullets": ["Growth has been steady."], "figures": []},
    {"title": "Revenue compounds steadily", "role": "point", "bullets": ["Revenue rose year over year."],
     "figures": [
         {"metric": "revenue", "entity": "AcmeCo", "period": "FY2023", "value": 120_000_000,
          "unit": "EUR", "source_id": "user_data", "source_span": "FY23 EUR 120M"},
         {"metric": "revenue", "entity": "AcmeCo", "period": "FY2024", "value": 128_000_000,
          "unit": "EUR", "source_id": "user_data", "source_span": "FY24 EUR 128M"}]},
    {"title": "Margins are solid", "role": "point", "bullets": ["Operating leverage is improving."], "figures": []},
    {"title": "Concentration risks temper the case", "role": "section",
     "bullets": ["Top customers are concentrated."], "figures": []},
    {"title": "Keep investing in the core", "role": "recommendation",
     "bullets": ["Stay the course."], "figures": []},
]}


def test_fit_text_step_tightens_overlong_lines_via_the_model():
    from lighthouse.render.slides import BULLET_LIMIT

    ir = DeckIR(title="t")
    ir.nodes.append(ArgumentNode(id="n1", kind="thesis", text="A short title", slide=1))
    ir.nodes.append(ArgumentNode(id="n1_b0", kind="evidence", text="x" * (BULLET_LIMIT + 20), slide=1))
    fake = FakeLLM([{"text": "A concise version that fits comfortably."}])

    fit_text_step(fake)(ir)

    assert next(n for n in ir.nodes if n.id == "n1_b0").text == "A concise version that fits comfortably."
    assert len(fake.calls) == 1  # only the over-long bullet asked the model; the short title did not


def test_compose_reprompts_once_when_the_slide_count_is_wrong():
    # the composer first returns too few slides; a single corrective pass yields exactly n_slides
    short = {"deck_type": "memo", "slides": COMPOSE_OUT["slides"][:3]}  # 3, but we ask for 5
    fake = FakeLLM([SEED_QUERIES, short, COMPOSE_OUT, NEEDS_QUERIES])
    steps = finance_steps(fake, FakeResearchProvider(), brief="Assess AcmeCo.",
                          data="FY23 EUR 120M, FY24 EUR 128M", n_slides=5)

    res = Orchestrator(build_finance_phases(steps), reviser=lambda ir, v: ir).run(DeckIR(title="AcmeCo"))

    assert res.status == "completed"
    assert len(fake.calls) == 4  # seed, compose (wrong count), corrective compose, enrich
    assert sum(1 for n in res.ir.nodes if n.slide is not None and n.kind != "evidence") == 5


def test_composed_deck_runs_process_to_clean_completion():
    # call order: seed research (json), compose (tool), enrich research (json)
    fake = FakeLLM([SEED_QUERIES, COMPOSE_OUT, NEEDS_QUERIES])
    provider = FakeResearchProvider()  # no extra docs; figures ground in user data
    steps = finance_steps(fake, provider, brief="Assess AcmeCo for investment.",
                          data="FY23 EUR 120M, FY24 EUR 128M", n_slides=5)

    res = Orchestrator(build_finance_phases(steps), reviser=lambda ir, v: ir).run(DeckIR(title="AcmeCo"))

    assert res.status == "completed"
    assert hard_count(run_all(res.ir)) == 0
    assert len(fake.calls) == 3  # seed research, compose, enrich research
    assert provider.queries      # research steps actually ran
    # the whole deck was composed: thesis + recommendation present, narrating titles kept
    kinds = {n.kind for n in res.ir.nodes}
    assert {"thesis", "recommendation"} <= kinds
    lead2 = next(n for n in res.ir.nodes if n.slide == 2 and n.kind != "evidence")
    assert lead2.text == "Revenue compounds steadily" and lead2.locked
    # the grounded figures flow through to renderable, ledger-tied slides
    figs = [f for s in build_slides(res.ir) for f in s.figures]
    assert {f.value for f in figs} == {120_000_000, 128_000_000}
