"""M5 verification: gate catches every seeded defect, baseline catches none, no FPs."""

from tests.eval.ablation import run_ablation


def test_gate_beats_baseline():
    r = run_ablation()
    assert r["recall_with_gate"] == 1.0  # catches every seeded defect class
    assert r["recall_without_gate"] == 0.0  # baseline ships them all
    assert r["false_positive_on_clean"] is False  # clean gold deck stays clean
    assert r["recall_with_gate"] > r["recall_without_gate"]
