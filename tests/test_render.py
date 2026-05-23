"""M4 verification: render produces a .pptx whose figures tie back to the ledger."""

from pptx import Presentation

from lighthouse.render import build_slides, render_pptx
from tests.fixtures.gold import build_gold_deck


def test_every_figure_ties_to_a_ledger_value():
    deck = build_gold_deck()
    for spec in build_slides(deck):
        for fig in spec.figures:
            assert fig.value == deck.claim(fig.claim_id).value  # no free-floating numbers


def test_renders_a_nonempty_pptx(tmp_path):
    deck = build_gold_deck()
    out = render_pptx(deck, str(tmp_path / "deck.pptx"))

    prs = Presentation(out)
    assert len(prs.slides) == len({n.slide for n in deck.nodes if n.slide is not None})
    assert (tmp_path / "deck.pptx").stat().st_size > 0
