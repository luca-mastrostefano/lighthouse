"""Verification: figures written into slide prose must trace to a ledger claim."""

from lighthouse.verify import run_all
from lighthouse.verify.prose import ProseGrounding, _figures
from tests.fixtures.gold import build_gold_deck


def test_extracts_only_marked_figures():
    figs = _figures("Revenue hit $128M in 2024, up 6.7% across 3 regions and 500 GWh capacity")
    joined = " ".join(figs)
    assert "$128M" in joined and "6.7%" in joined and "500 GWh" in joined  # money / percent / scale
    assert "2024" not in figs and "3" not in figs  # bare year / count are ignored


def test_grounded_prose_passes_and_ungrounded_is_flagged():
    deck = build_gold_deck()  # "Revenue grew 6.7%" is backed by the 0.0667 growth claim
    assert ProseGrounding().check(deck) == []

    deck.node("thesis").text = "AcmeCo will reach $500M revenue by FY27"  # 500M is not in the ledger
    viols = [v for v in run_all(deck) if v.constraint == "prose_grounding"]
    assert [v.location for v in viols] == ["thesis"]


def test_figure_matching_a_claim_value_passes():
    deck = build_gold_deck()
    deck.node("thesis").text = "Revenue reached EUR 128M"  # matches the rev_fy24 claim (128,000,000)
    assert [v for v in run_all(deck) if v.constraint == "prose_grounding"] == []
