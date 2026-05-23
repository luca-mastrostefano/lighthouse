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


# A market-size figure that exists ONLY via research, not in user data.
PLANNER_OUT = {
    "nodes": [
        {"id": "thesis", "kind": "thesis", "text": "AcmeCo is a durable compounder.", "slide": 1},
        {"id": "sec_market", "kind": "section", "text": "Market", "slide": 2},
        {"id": "pt_market", "kind": "point", "text": "Large and growing TAM.", "slide": 2},
        {"id": "sec_risks", "kind": "section", "text": "Risks", "slide": 3},
        {"id": "pt_risk", "kind": "point", "text": "Concentration risk.", "slide": 3},
        {"id": "rec", "kind": "recommendation", "text": "Increase the position.", "slide": 4},
    ],
    "edges": [
        {"src": "pt_market", "dst": "sec_market", "relation": "supports"},
        {"src": "sec_market", "dst": "thesis", "relation": "supports"},
        {"src": "pt_risk", "dst": "sec_risks", "relation": "supports"},
        {"src": "sec_risks", "dst": "thesis", "relation": "supports"},
        {"src": "pt_market", "dst": "rec", "relation": "supports"},
    ],
}
CLAIMS_OUT = {"claims": [
    {"id": "tam", "metric": "tam", "entity": "market", "period": "FY2024",
     "value": 5_000_000_000, "unit": "EUR",
     "source_ref": {"source_id": "web_tam", "span": "TAM is EUR 5,000,000,000 in 2024", "kind": "live_data"},
     "attach_to": "pt_market"},
]}


def test_research_sourced_claim_grounds_through_the_process():
    tam_doc = Document(source_id="web_tam", kind="live_data",
                       content="The market TAM is EUR 5,000,000,000 in 2024.", url="http://x/tam")
    provider = FakeResearchProvider([tam_doc])
    writer = {"headline": "Sharper takeaway", "bullets": ["Point A.", "Point B."], "figure_claim_ids": []}
    blueprint = {"deck_type": "investment memo", "sections": [{"title": "Market", "purpose": "size it"}]}
    narration = {"titles": [{"slide": 1, "title": "AcmeCo compounds durably"},
                            {"slide": 2, "title": "Large market opportunity"},
                            {"slide": 3, "title": "Concentration risks remain"},
                            {"slide": 4, "title": "Increase the position"}]}
    fake = FakeLLM([{"queries": ["market size"]}, blueprint, PLANNER_OUT, narration,
                    {"queries": ["tam"]}, CLAIMS_OUT, *([writer] * 4)])  # +narration in structure

    steps = finance_steps(fake, provider, brief="Assess AcmeCo.", data="", n_slides=4)
    res = Orchestrator(build_finance_phases(steps), reviser=lambda ir, v: ir).run(DeckIR(title="AcmeCo"))

    assert res.status == "completed"
    assert hard_count(run_all(res.ir)) == 0
    web_claims = [c for c in res.ir.claims if c.source_ref and c.source_ref.kind == "live_data"]
    assert [c.id for c in web_claims] == ["tam"]  # the deck stands on a researched figure
