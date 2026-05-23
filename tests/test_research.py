"""Verification for the research layer: source index, provider parsing, and a
web-sourced claim grounding through the full process -- all offline via fakes."""

from lighthouse.agent import Orchestrator, build_finance_phases
from lighthouse.derive import finance_steps
from lighthouse.ir import DeckIR
from lighthouse.research import AnthropicWebSearchProvider, Document, SourceIndex
from lighthouse.verify import hard_count, run_all
from tests.fixtures.fake_llm import FakeLLM
from tests.fixtures.fake_research import FakeResearchProvider


def test_source_index_orders_user_data_first():
    idx = SourceIndex()
    idx.add(Document(source_id="web1", kind="live_data", content="web fact", url="http://x"))
    idx.add_user_data("user fact")
    corpus = idx.corpus()
    assert corpus.index("user fact") < corpus.index("web fact")
    assert "url:http://x" in corpus and len(idx) == 2


def test_web_search_provider_parses_documents():
    fake = FakeLLM([{"documents": [
        {"source_id": "imf", "url": "http://imf.org", "title": "WEO", "content": "GDP grew 3.2%"},
        {"source_id": "blank", "content": ""},  # dropped: no content
    ]}])
    docs = AnthropicWebSearchProvider(fake).search("global gdp growth")
    assert [d.source_id for d in docs] == ["imf"]
    assert docs[0].kind == "live_data" and docs[0].url == "http://imf.org"


# A market-size figure that exists ONLY via research, not in user data -- the composer cites it.
COMPOSE_OUT = {"deck_type": "investment memo", "slides": [
    {"title": "AcmeCo compounds durably", "role": "thesis", "bullets": ["Strong fundamentals."], "figures": []},
    {"title": "Large market opportunity", "role": "point", "bullets": ["The TAM is large and growing."],
     "figures": [{"metric": "tam", "entity": "market", "period": "FY2024", "value": 5_000_000_000,
                  "unit": "EUR", "source_id": "web_tam", "source_span": "TAM is EUR 5,000,000,000 in 2024"}]},
    {"title": "Concentration risks remain", "role": "section",
     "bullets": ["Customers are concentrated."], "figures": []},
    {"title": "Increase the position", "role": "recommendation", "bullets": ["Add exposure."], "figures": []},
]}


def test_research_sourced_figure_grounds_through_the_process():
    tam_doc = Document(source_id="web_tam", kind="live_data",
                       content="The market TAM is EUR 5,000,000,000 in 2024.", url="http://x/tam")
    provider = FakeResearchProvider([tam_doc])  # seed research fetches it; the composer cites it
    fake = FakeLLM([{"queries": ["market size"]}, COMPOSE_OUT, {"queries": ["tam"]}])

    steps = finance_steps(fake, provider, brief="Assess AcmeCo.", data="", n_slides=4)
    res = Orchestrator(build_finance_phases(steps), reviser=lambda ir, v: ir).run(DeckIR(title="AcmeCo"))

    assert res.status == "completed"
    assert hard_count(run_all(res.ir)) == 0
    web_claims = [c for c in res.ir.claims if c.source_ref and c.source_ref.kind == "live_data"]
    assert [c.value for c in web_claims] == [5_000_000_000]  # the deck stands on a researched figure
