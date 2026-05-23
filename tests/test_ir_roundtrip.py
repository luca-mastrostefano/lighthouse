"""M0 verification: the IR survives a serialize -> reload round-trip unchanged."""

from lighthouse.ir import DeckIR
from tests.fixtures.gold import build_gold_deck


def test_gold_deck_roundtrips():
    deck = build_gold_deck()
    reloaded = DeckIR.model_validate_json(deck.model_dump_json())
    assert reloaded == deck


def test_lookups():
    deck = build_gold_deck()
    assert deck.claim("rev_fy24").value == 128_000_000
    assert deck.node("pt_revenue").slide == 3
