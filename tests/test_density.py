"""Verification: slide-density advisory flags overcrowded slides (warn, never blocks)."""

from lighthouse.ir import ArgumentNode
from lighthouse.verify.density import SlideDensity
from tests.fixtures.gold import build_gold_deck


def test_clean_deck_has_no_density_warning():
    assert SlideDensity().check(build_gold_deck()) == []


def test_overcrowded_slide_is_flagged_as_warn():
    deck = build_gold_deck()
    for i in range(7):  # 7 bullets * 10 words = over both the bullet and word limits
        deck.nodes.append(ArgumentNode(id=f"b{i}", kind="evidence",
                                       text="one two three four five six seven eight nine ten", slide=3))
    viols = SlideDensity().check(deck)
    assert any("slide 3" in v.message and v.severity == "warn" for v in viols)
