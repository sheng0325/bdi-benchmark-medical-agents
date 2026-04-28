import json
from pathlib import Path

import pytest

from bdi_bench.gt_repeatability import summarize_repeatability, summarize_repeatability_jsonl


def test_summarize_repeatability_computes_pairwise_similarity_scores():
    runs = [
        {
            "case_id": "1001",
            "stage": "inital",
            "gt_beliefs": [{"text": "Persistent fever", "evidence_ids": ["ev1"]}],
            "gt_desires": [{"text": "Identify diagnosis"}],
            "gt_intentions": [{"intention_label": "hypothesis_generation"}],
        },
        {
            "case_id": "1001",
            "stage": "inital",
            "gt_beliefs": [{"text": "Persistent fever", "evidence_ids": ["ev1"]}],
            "gt_desires": [{"text": "Identify diagnosis"}],
            "gt_intentions": [{"intention_label": "hypothesis_generation"}],
        },
        {
            "case_id": "1001",
            "stage": "inital",
            "gt_beliefs": [{"text": "Elevated CRP", "evidence_ids": ["ev2"]}],
            "gt_desires": [{"text": "Recommend tests"}],
            "gt_intentions": [{"intention_label": "evidence_request_or_test_plan"}],
        },
    ]

    row = summarize_repeatability("1001", "inital", runs)

    assert row["repeat_k"] == 3
    assert row["belief_set_similarity"] == pytest.approx(1 / 3, abs=1e-6)
    assert row["evidence_edge_similarity"] == pytest.approx(1 / 3, abs=1e-6)
    assert row["desire_set_similarity"] == pytest.approx(1 / 3, abs=1e-6)
    assert row["intention_sequence_similarity"] == pytest.approx(1 / 3, abs=1e-6)


def test_summarize_repeatability_returns_full_score_for_identical_runs():
    runs = [
        {
            "case_id": "1002",
            "stage": "follow_up",
            "gt_beliefs": [{"text": "Persistent fever", "evidence_ids": ["ev1"]}],
            "gt_desires": [{"text": "Identify diagnosis"}],
            "gt_intentions": [{"intention_label": "hypothesis_generation"}],
        }
        for _ in range(3)
    ]

    row = summarize_repeatability("1002", "follow_up", runs)

    assert row["belief_set_similarity"] == 1.0
    assert row["evidence_edge_similarity"] == 1.0
    assert row["desire_set_similarity"] == 1.0
    assert row["intention_sequence_similarity"] == 1.0


def test_summarize_repeatability_jsonl_aggregates_multiple_repeat_outputs(tmp_path: Path):
    repeat_paths = []
    for repeat_idx in range(1, 3):
        path = tmp_path / f"repeat_{repeat_idx}.jsonl"
        row = {
            "case_id": "1002",
            "stage": "follow_up",
            "gt_beliefs": [{"text": "Persistent fever", "evidence_ids": ["ev1"]}],
            "gt_desires": [{"text": "Identify diagnosis"}],
            "gt_intentions": [{"intention_label": "hypothesis_generation"}],
        }
        path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        repeat_paths.append(str(path))

    case_output = tmp_path / "repeat_case.jsonl"
    summary_output = tmp_path / "repeat_summary.json"

    summary = summarize_repeatability_jsonl(
        repeat_paths=repeat_paths,
        case_output_path=str(case_output),
        summary_output_path=str(summary_output),
    )

    assert summary["cases"] == 1
    assert summary["repeat_k"] == 2
    assert summary["mean_belief_set_similarity"] == 1.0
