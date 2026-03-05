import pytest

from bdi_bench.text_utils import hybrid_overlap_score, numeric_unit_bonus


def test_hybrid_overlap_score_prefers_high_priority_section() -> None:
    text = "Troponin is elevated."
    evidence = "Troponin is elevated."
    score_high = hybrid_overlap_score(text, evidence, "Initial Test Results")
    score_low = hybrid_overlap_score(text, evidence, "Basic Information")
    assert score_high > score_low


def test_numeric_unit_bonus_applies_when_both_have_numbers_and_units() -> None:
    a = "SpO2 80% and PaO2 325.4 mmHg"
    b = "PaO2 was 325.4 mmHg with SpO2 at 80%"
    c = "Patient had hypoxemia"
    assert numeric_unit_bonus(a, b) > numeric_unit_bonus(a, c)


def test_hybrid_overlap_score_is_clamped() -> None:
    score = hybrid_overlap_score("x", "y", "Clinical Presentation")
    assert score >= 0.0
    assert score <= 1.0
