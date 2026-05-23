"""Verification: source faithfulness catches values that don't match their cited span."""

from lighthouse.ir import Claim, SourceRef
from lighthouse.verify import run_all
from lighthouse.verify.faithfulness import SourceFaithfulness, _magnitudes
from tests.fixtures.gold import build_gold_deck


def test_magnitude_parsing():
    assert _magnitudes("Total revenue: EUR 120.0M") == [120_000_000]
    assert _magnitudes("ARR of $1.2bn up from 800M") == [1_200_000_000, 800_000_000]
    assert _magnitudes("128,500,000 EUR") == [128_500_000]


def test_percentage_span_matches_ratio_claim():
    # "55%" should satisfy a claim stored as the ratio 0.55
    assert 0.55 in _magnitudes("top 3 customers represent 55% of revenue")


def test_gold_deck_is_source_faithful():
    assert SourceFaithfulness().check(build_gold_deck()) == []


def test_value_not_in_span_is_caught():
    deck = build_gold_deck()
    deck.claim("rev_fy24").value = 138_000_000  # span still reads "EUR 128.0M"
    viols = [v for v in run_all(deck) if v.constraint == "source_faithfulness"]
    assert [v.location for v in viols] == ["rev_fy24"]


def test_derived_and_assumption_claims_are_skipped():
    deck = build_gold_deck()
    # derived growth claim has no source_ref -> not a faithfulness target
    assert all(v.location != "rev_growth_fy24" for v in SourceFaithfulness().check(deck))

    deck.claims.append(Claim(id="tam", metric="tam", entity="market", period="FY2024",
                             value=5_000_000_000, unit="EUR",
                             source_ref=SourceRef(source_id="est", span="management estimate", kind="assumption")))
    assert SourceFaithfulness().check(deck) == []  # assumptions carry no source figure
