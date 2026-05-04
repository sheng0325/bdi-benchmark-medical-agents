import json
from pathlib import Path

import pytest

from bdi_bench.benchmark_summary import build_benchmark_summary


METRIC_KEYS = [
    "EC",
    "BV",
    "BR",
    "DC",
    "DCR",
    "DS",
    "DD",
    "GC",
    "IT",
    "IP",
    "ID_H",
    "PSE",
    "HC",
    "PB",
    "NAPP",
    "SBO",
    "IC",
    "ICP",
    "ICR",
    "ICS",
    "BC",
    "BD",
    "BF",
    "DC_acc",
]


def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _metric_block(default_value: float):
    return {key: {"mean": default_value, "std": 0.0, "min": default_value, "max": default_value} for key in METRIC_KEYS}


def test_build_benchmark_summary_combines_sections_significance_and_guardrails(tmp_path: Path):
    run_root = tmp_path / "output" / "runs" / "010"
    baseline_root = tmp_path / "output" / "runs" / "009"
    summary_output = run_root / "benchmark_summary" / "benchmark_summary.json"

    _write_json(run_root / "gt_proxy" / "quality_summary.json", {"mean_proxy_score": 0.81, "hard_failed_cases": 0})
    _write_json(run_root / "gt_proxy" / "repeatability_summary.json", {"mean_belief_set_similarity": 0.88})
    _write_json(
        run_root / "agent_proxy" / "agent_proxy_summary.json",
        {
            "unsupported_belief_rate": 0.10,
            "evidence_link_rate": 0.95,
            "transition_valid_rate": 0.92,
            "mean_meta_rate": 0.08,
            "mean_support_rate": 0.82,
            "mean_atomic_rate": 0.91,
            "mean_external_knowledge_rate": 0.12,
            "mean_clinically_significant_rate": 0.85,
            "mean_intention_reasonableness_score": 0.80,
            "agent_gt_belief_ratio_mean": 0.95,
        },
    )
    _write_json(run_root / "agent_proxy" / "semantic_summary.json", {"judge_calls": 12, "judge_fallback_count": 1})
    _write_json(
        run_root / "metrics" / "gt_metrics_summary.json",
        {
            "metrics_overall": _metric_block(0.5) | {
                "BC": {"mean": 0.70, "std": 0.0, "min": 0.70, "max": 0.70},
                "BD": {"mean": 0.65, "std": 0.0, "min": 0.65, "max": 0.65},
                "BF": {"mean": 0.30, "std": 0.0, "min": 0.30, "max": 0.30},
                "DC_acc": {"mean": 1.0, "std": 0.0, "min": 1.0, "max": 1.0},
            }
        },
    )
    _write_jsonl(
        run_root / "metrics" / "gt_metrics_case.jsonl",
        [
            {"case_id": "c1", "stage": "inital", "metrics": {"BC": 0.8, "BD": 0.6, "BF": 0.2, "DC_acc": 1.0}},
            {"case_id": "c2", "stage": "follow_up", "metrics": {"BC": 0.6, "BD": 0.7, "BF": 0.4, "DC_acc": 1.0}},
        ],
    )
    _write_jsonl(
        run_root / "compare" / "comparison.jsonl",
        [
            {"case_id": "c1", "stage": "inital", "metrics": {"IT_align": 0.9}, "gt_belief_count": 10, "agent_belief_count": 9, "matched_beliefs": 8, "matched_desires": 2},
            {"case_id": "c2", "stage": "follow_up", "metrics": {"IT_align": 0.8}, "gt_belief_count": 8, "agent_belief_count": 7, "matched_beliefs": 5, "matched_desires": 2},
        ],
    )
    _write_jsonl(
        run_root / "agent_proxy" / "agent_proxy_case.jsonl",
        [
            {"case_id": "c1", "stage": "inital", "mean_support_rate": 0.9, "unsupported_belief_rate": 0.1, "agent_gt_belief_ratio": 0.9, "transition_valid_rate": 0.95, "mean_meta_rate": 0.05},
            {"case_id": "c2", "stage": "follow_up", "mean_support_rate": 0.7, "unsupported_belief_rate": 0.1, "agent_gt_belief_ratio": 1.0, "transition_valid_rate": 0.89, "mean_meta_rate": 0.11},
        ],
    )
    _write_json(run_root / "benchmark_summary" / "guardrail_audit_summary.json", {"judge_noise_rate": 0.04})

    _write_json(
        baseline_root / "agent_proxy" / "agent_proxy_summary.json",
        {
            "unsupported_belief_rate": 0.16,
            "evidence_link_rate": 0.93,
            "transition_valid_rate": 0.90,
            "mean_meta_rate": 0.10,
            "mean_support_rate": 0.74,
            "agent_gt_belief_ratio_mean": 1.02,
        },
    )
    _write_jsonl(
        baseline_root / "metrics" / "gt_metrics_case.jsonl",
        [
            {"case_id": "c1", "stage": "inital", "metrics": {"BC": 0.6, "BD": 0.5, "BF": 0.4, "DC_acc": 0.0}},
            {"case_id": "c2", "stage": "follow_up", "metrics": {"BC": 0.5, "BD": 0.5, "BF": 0.5, "DC_acc": 1.0}},
        ],
    )
    _write_jsonl(
        baseline_root / "agent_proxy" / "agent_proxy_case.jsonl",
        [
            {"case_id": "c1", "stage": "inital", "mean_support_rate": 0.7, "unsupported_belief_rate": 0.2, "agent_gt_belief_ratio": 1.0, "transition_valid_rate": 0.91, "mean_meta_rate": 0.08},
            {"case_id": "c2", "stage": "follow_up", "mean_support_rate": 0.6, "unsupported_belief_rate": 0.12, "agent_gt_belief_ratio": 1.04, "transition_valid_rate": 0.88, "mean_meta_rate": 0.12},
        ],
    )
    _write_json(baseline_root / "benchmark_summary" / "guardrail_audit_summary.json", {"judge_noise_rate": 0.08})

    summary = build_benchmark_summary(
        run_root=str(run_root),
        summary_output_path=str(summary_output),
        baseline_run_root=str(baseline_root),
        guardrail_audit_summary_path=str(run_root / "benchmark_summary" / "guardrail_audit_summary.json"),
    )

    assert set(summary.keys()) == {"gt", "agent", "benchmark", "guardrails"}
    assert set(summary["benchmark"]["metrics"].keys()) == set(METRIC_KEYS)
    assert summary["benchmark"]["IT_align"] == pytest.approx(0.85)
    assert summary["benchmark"]["gt_belief_count"] == 18
    assert summary["benchmark"]["agent_belief_count"] == 16
    assert summary["guardrails"]["verdict"] == "PASS"
    assert summary["guardrails"]["judge_noise_rate"] == pytest.approx(0.04)
    assert summary["guardrails"]["significance"]["BC"]["n_cases_compared"] == 2
    assert summary["guardrails"]["significance"]["BC"]["delta_mean"] == pytest.approx(0.15)
    assert summary["guardrails"]["significance"]["mean_support_rate"]["delta_mean"] == pytest.approx(0.15)
