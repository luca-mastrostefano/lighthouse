"""M1 verification: the formal gate passes a clean deck and catches seeded defects."""

import copy

from lighthouse.ir import Claim, SourceRef
from lighthouse.verify import hard_count, run_all
from lighthouse.verify.consistency import CrossSlideConsistency
from tests.fixtures.gold import build_gold_deck


def test_clean_deck_passes():
    assert run_all(build_gold_deck()) == []


def test_numeric_mismatch_caught():
    deck = build_gold_deck()
    deck.claim("rev_growth_fy24").value = 0.12  # truth is ~0.067
    viols = [v for v in run_all(deck) if v.constraint == "numeric_consistency"]
    assert len(viols) == 1
    assert viols[0].location == "rev_growth_fy24"
    assert "0.06" in viols[0].suggested_fix  # points at the correct value


def test_unsourced_claim_caught():
    deck = build_gold_deck()
    deck.claim("rev_fy24").source_ref = None  # not derived, now ungrounded
    viols = [v for v in run_all(deck) if v.constraint == "grounding"]
    assert [v.location for v in viols] == ["rev_fy24"]


def test_cross_slide_contradiction_caught_with_conflict_set():
    deck = build_gold_deck()
    # A second slide asserts a different FY2024 revenue -> contradiction.
    deck.claims.append(
        Claim(
            id="rev_fy24_slide14",
            metric="revenue",
            entity="AcmeCo",
            period="FY2024",
            value=139_000_000,
            unit="EUR",
            source_ref=SourceRef(
                source_id="deck_appendix", span="FY24 revenue EUR 139M", kind="user_doc"
            ),
        )
    )
    viols = [v for v in run_all(deck) if v.constraint == "cross_slide_consistency"]
    assert len(viols) == 1
    conflict = viols[0].location
    assert "rev_fy24" in conflict and "rev_fy24_slide14" in conflict


def test_within_tolerance_is_not_a_contradiction():
    deck = build_gold_deck()
    deck.claims.append(
        Claim(
            id="rev_fy24_rounded",
            metric="revenue",
            entity="AcmeCo",
            period="FY2024",
            value=128_100_000,  # 0.08% off -> within tolerance band
            unit="EUR",
            source_ref=SourceRef(source_id="x", span="~128M", kind="user_doc"),
        )
    )
    assert CrossSlideConsistency().check(deck) == []


def test_hard_count_helper():
    deck = build_gold_deck()
    deck.claim("rev_growth_fy24").value = 0.12
    assert hard_count(run_all(deck)) == 1
