"""M4 verification: render produces a .pptx whose figures tie back to the ledger."""

from pptx import Presentation

from lighthouse.render import build_slides, render_pptx
from tests.fixtures.gold import build_gold_deck


def test_every_figure_ties_to_a_ledger_value():
    deck = build_gold_deck()
    for spec in build_slides(deck):
        for fig in spec.figures:
            assert fig.value == deck.claim(fig.claim_id).value  # no free-floating numbers


def test_same_unit_figures_become_a_chart_and_others_stay_cards():
    from lighthouse.render.pptx import _payload

    payload = _payload(build_gold_deck())
    charted = [s for s in payload["slides"] if s["chart"]]
    assert len(charted) == 1                                    # the revenue slide (two EUR figures)
    chart = charted[0]["chart"]
    assert len(chart["values"]) == 2 and "M" in chart["caption"]  # two bars, scaled to millions
    assert any("%" in c["display"] for c in charted[0]["cards"])  # the ratio figure stays a card


def test_payload_carries_source_footnotes():
    from lighthouse.render.pptx import _payload

    payload = _payload(build_gold_deck())  # revenue figures cite fy23/fy24 sources
    assert all(isinstance(s["sources"], list) for s in payload["slides"])
    assert any(s["sources"] for s in payload["slides"])  # at least one slide cites a source


def test_renders_a_nonempty_pptx(tmp_path):
    deck = build_gold_deck()
    out = render_pptx(deck, str(tmp_path / "deck.pptx"))

    prs = Presentation(out)
    content_slides = len({n.slide for n in deck.nodes if n.slide is not None})
    assert len(prs.slides) == content_slides + 1  # a title/cover slide precedes the content
    assert (tmp_path / "deck.pptx").stat().st_size > 0
