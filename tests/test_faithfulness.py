"""Verification: source faithfulness catches values that don't match their cited span."""

from lighthouse.ir import Claim, SourceRef
from lighthouse.verify import run_all
from lighthouse.verify.faithfulness import SourceFaithfulness, _magnitudes
from tests.fixtures.gold import build_gold_deck


def test_magnitude_parsing():
    assert 120_000_000 in _magnitudes("Total revenue: EUR 120.0M")
    m = _magnitudes("ARR of $1.2bn up from 800M")
    assert 1_200_000_000 in m and 800_000_000 in m
    assert 128_500_000 in _magnitudes("128,500,000 EUR")


def test_unit_word_and_energy_scales():
    assert 1.8699e12 in _magnitudes("Market size USD 1,869.9 billion by 2030")
    assert 5e11 in _magnitudes("aiming for over 500 GWh capacity by 2030")
    assert 3e12 in _magnitudes("demand expected to reach more than 3 TWh in 2030")
    assert -0.13 in _magnitudes("$84/kWh (2025, -13% YoY)")          # explicit negative %
    assert -0.2 in _magnitudes("Battery prices fell 20% in 2024")    # sign-agnostic %


def test_word_fractions_and_range_midpoints():
    assert any(abs(x - 2 / 3) < 1e-3 for x in _magnitudes("almost two-thirds of cars sold"))
    assert 0.9 in _magnitudes("nine-tenths of fleets electrified") and 0.1 in _magnitudes("a tenth of the market")
    assert -0.15 in _magnitudes("prices dropped 10-20% in 2024")   # midpoint of the range
    assert 0.15 in _magnitudes("up 10 to 20% over the year")       # "to" form


def test_percentage_points_and_scale_word_ranges():
    assert 0.09 in _magnitudes("BYD increased market share by 9 percentage points")  # 9pp -> 0.09
    assert 9.0 in _magnitudes("up 9pp year over year")
    assert 20_500_000 in _magnitudes("'global_2025': '~20-21 million units'")        # range midpoint


def test_llm_confirmer_suppresses_a_parser_false_positive():
    from lighthouse.verify.faithfulness import SourceFaithfulness, set_confirmer

    deck = build_gold_deck()
    deck.claim("rev_fy24").source_ref.span = "one hundred twenty-eight million"  # regex can't match 128,000,000
    assert SourceFaithfulness().check(deck)  # flagged by the parser

    set_confirmer(lambda span, value, metric: True)  # an LLM says the span supports it
    try:
        assert SourceFaithfulness().check(deck) == []  # suppressed
    finally:
        set_confirmer(None)  # reset the module-level hook
    assert SourceFaithfulness().check(deck)  # flagged again once the fallback is removed


def test_plus_qualifier_before_scale_word():
    # "2.5+ million" (2.5 or more, in millions) must read as 2,500,000, not 2.5
    assert 2_500_000 in _magnitudes("Chinese EV exports doubled to record 2.5+ million in 2025")


def test_ratio_phrases():
    assert any(abs(x - 1 / 9) < 1e-6 for x in _magnitudes("~1 in 9 cars"))
    assert 0.25 in _magnitudes("Europe ~1 in 4 cars electric by 2030")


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
