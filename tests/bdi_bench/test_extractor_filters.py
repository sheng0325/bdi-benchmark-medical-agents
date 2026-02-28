import pytest

from bdi_bench.llm_extractor import _merge_chunk_outputs


def test_merge_chunk_outputs_applies_hard_filters() -> None:
    evidence_bank = [
        {"evidence_id": "ev1", "sentence_text": "Troponin elevation indicates myocardial injury."},
        {"evidence_id": "ev2", "sentence_text": "Chest pain started 5 days ago."},
        {"evidence_id": "ev3", "sentence_text": "ECG showed lateral T-wave inversion."},
    ]
    chunk_outputs = [
        {
            "beliefs": [
                {
                    "text": "Troponin elevation indicates myocardial injury.",
                    "candidate_evidence_ids": ["ev1"],
                    "polarity": "affirm",
                    "certainty": 0.9,
                },
                {
                    "text": "All specialists reached full consensus and we should terminate discussion.",
                    "candidate_evidence_ids": ["ev1"],
                    "polarity": "affirm",
                    "certainty": 0.8,
                },
                {
                    "text": "xqzv blorpt qqq",  # intentionally unmatched
                    "candidate_evidence_ids": [],
                    "polarity": "affirm",
                    "certainty": 0.6,
                },
                {
                    "text": "Renal biopsy confirms nephritis.",
                    "candidate_evidence_ids": ["ev2"],
                    "polarity": "affirm",
                    "certainty": 0.7,
                },
            ],
            "desires": [],
            "intentions": [{"intention_label": "evidence_interpretation"}],
            "extract_confidence": 0.92,
        }
    ]

    beliefs, _, _, _, stats = _merge_chunk_outputs(
        chunk_outputs,
        run_id="run1",
        turn_id=2,
        evidence_bank=evidence_bank,
        max_beliefs_per_turn=6,
        belief_min_overlap=0.35,
        filter_meta_beliefs=True,
    )

    assert len(beliefs) == 1
    assert beliefs[0]["text"] == "Troponin elevation indicates myocardial injury."
    assert beliefs[0]["candidate_evidence_ids"] == ["ev1"]

    assert stats["belief_count_raw"] == 4
    assert stats["belief_count_kept"] == 1
    assert stats["belief_drop_rate"] == pytest.approx(0.75)

    reason_counts = stats["belief_drop_reason_counts"]
    assert reason_counts["meta_belief"] == 1
    assert reason_counts["no_evidence_id"] == 1
    assert reason_counts["low_overlap"] == 1
