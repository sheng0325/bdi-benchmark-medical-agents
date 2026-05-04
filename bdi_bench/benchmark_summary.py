"""Unified benchmark summary with guardrails and paired significance."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .io_utils import iter_jsonl, read_json, write_json


BENCHMARK_METRIC_KEYS = [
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


def _safe_mean(values: Sequence[float]) -> float:
    return round(mean(values), 6) if values else 0.0


def _load_json_or_empty(path: Path) -> Dict[str, Any]:
    return read_json(str(path)) if path.exists() else {}


def _load_jsonl_or_empty(path: Path) -> List[Dict[str, Any]]:
    return list(iter_jsonl(str(path))) if path.exists() else []


def _pair_rows(candidate_rows: Sequence[Dict[str, Any]], baseline_rows: Sequence[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    baseline_index = {
        "{}|{}".format(row.get("case_id"), row.get("stage")): row
        for row in baseline_rows
    }
    pairs = []
    for row in candidate_rows:
        key = "{}|{}".format(row.get("case_id"), row.get("stage"))
        if key in baseline_index:
            pairs.append((row, baseline_index[key]))
    return pairs


def _extract_metric(row: Dict[str, Any], metric_key: str) -> Optional[float]:
    if metric_key in row:
        value = row.get(metric_key)
    else:
        value = (row.get("metrics") or {}).get(metric_key)
    try:
        return float(value)
    except Exception:
        return None


def _binom_cdf(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    total = 0.0
    for i in range(0, k + 1):
        total += math.comb(n, i)
    return total / float(2**n)


def _paired_significance(candidate_rows: Sequence[Dict[str, Any]], baseline_rows: Sequence[Dict[str, Any]], metric_key: str) -> Dict[str, Any]:
    pairs = _pair_rows(candidate_rows, baseline_rows)
    diffs: List[float] = []
    for candidate, baseline in pairs:
        candidate_value = _extract_metric(candidate, metric_key)
        baseline_value = _extract_metric(baseline, metric_key)
        if candidate_value is None or baseline_value is None:
            continue
        diffs.append(candidate_value - baseline_value)

    if not diffs:
        return {"delta_mean": 0.0, "p_value": 1.0, "effect_size": 0.0, "n_cases_compared": 0}

    non_zero = [diff for diff in diffs if abs(diff) > 1e-12]
    positive = sum(1 for diff in non_zero if diff > 0)
    negative = sum(1 for diff in non_zero if diff < 0)
    n = len(non_zero)
    if n == 0:
        p_value = 1.0
    else:
        tail = min(positive, negative)
        p_value = min(1.0, 2 * _binom_cdf(tail, n))

    delta_mean = mean(diffs)
    sd = pstdev(diffs) if len(diffs) > 1 else 0.0
    effect_size = (delta_mean / sd) if sd > 0 else (0.0 if abs(delta_mean) < 1e-12 else 999.0)
    return {
        "delta_mean": round(delta_mean, 6),
        "p_value": round(p_value, 6),
        "effect_size": round(effect_size, 6),
        "n_cases_compared": len(diffs),
    }


def _comparison_aggregates(comparison_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "IT_align": _safe_mean([float((row.get("metrics") or {}).get("IT_align") or 0.0) for row in comparison_rows]),
        "gt_belief_count": int(sum(int(row.get("gt_belief_count") or 0) for row in comparison_rows)),
        "agent_belief_count": int(sum(int(row.get("agent_belief_count") or 0) for row in comparison_rows)),
        "matched_beliefs": int(sum(int(row.get("matched_beliefs") or 0) for row in comparison_rows)),
        "matched_desires": int(sum(int(row.get("matched_desires") or 0) for row in comparison_rows)),
    }


def _comparison_ratio_index(comparison_rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    index: Dict[str, float] = {}
    for row in comparison_rows:
        gt_beliefs = int(row.get("gt_belief_count") or 0)
        agent_beliefs = int(row.get("agent_belief_count") or 0)
        ratio = (agent_beliefs / gt_beliefs) if gt_beliefs else 0.0
        index["{}|{}".format(row.get("case_id"), row.get("stage"))] = round(ratio, 6)
    return index


def _attach_agent_gt_ratio(case_rows: Sequence[Dict[str, Any]], comparison_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ratio_index = _comparison_ratio_index(comparison_rows)
    out: List[Dict[str, Any]] = []
    for row in case_rows:
        key = "{}|{}".format(row.get("case_id"), row.get("stage"))
        updated = dict(row)
        if updated.get("agent_gt_belief_ratio") is None:
            updated["agent_gt_belief_ratio"] = ratio_index.get(key)
        out.append(updated)
    return out


def _build_guardrail_section(
    agent_summary: Dict[str, Any],
    comparison_rows: Sequence[Dict[str, Any]],
    candidate_agent_proxy_case_rows: Sequence[Dict[str, Any]],
    baseline_agent_summary: Dict[str, Any],
    baseline_agent_proxy_case_rows: Sequence[Dict[str, Any]],
    audit_summary: Dict[str, Any],
    candidate_metric_case_rows: Sequence[Dict[str, Any]],
    baseline_metric_case_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    current = {
        "unsupported_belief_rate": float(agent_summary.get("unsupported_belief_rate") or 0.0),
        "evidence_link_rate": float(agent_summary.get("evidence_link_rate") or 0.0),
        "agent_gt_belief_ratio_mean": float(agent_summary.get("agent_gt_belief_ratio_mean") or 0.0),
        "transition_valid_rate": float(agent_summary.get("transition_valid_rate") or 0.0),
        "mean_meta_rate": float(agent_summary.get("mean_meta_rate") or 0.0),
        "judge_noise_rate": float(audit_summary.get("judge_noise_rate") or 0.0),
    }
    baseline = {
        "unsupported_belief_rate": float(baseline_agent_summary.get("unsupported_belief_rate") or 0.0),
        "evidence_link_rate": float(baseline_agent_summary.get("evidence_link_rate") or 0.0),
        "agent_gt_belief_ratio_mean": float(baseline_agent_summary.get("agent_gt_belief_ratio_mean") or 0.0),
        "transition_valid_rate": float(baseline_agent_summary.get("transition_valid_rate") or 0.0),
        "mean_meta_rate": float(baseline_agent_summary.get("mean_meta_rate") or 0.0),
        "judge_noise_rate": float(audit_summary.get("baseline_judge_noise_rate") or 0.0),
    }

    thresholds = {
        "unsupported_belief_rate": baseline["unsupported_belief_rate"] + 0.03,
        "evidence_link_rate": baseline["evidence_link_rate"] - 0.03,
        "agent_gt_belief_ratio_mean": max(1.15, baseline["agent_gt_belief_ratio_mean"] + 0.10),
        "judge_noise_rate": max(0.10, baseline["judge_noise_rate"] + 0.05),
        "transition_valid_rate": baseline["transition_valid_rate"] - 0.05,
        "mean_meta_rate": baseline["mean_meta_rate"] + 0.05,
    }

    status_by_metric = {
        "unsupported_belief_rate": "FAIL" if current["unsupported_belief_rate"] > thresholds["unsupported_belief_rate"] else "PASS",
        "evidence_link_rate": "FAIL" if current["evidence_link_rate"] < thresholds["evidence_link_rate"] else "PASS",
        "agent_gt_belief_ratio_mean": "FAIL" if current["agent_gt_belief_ratio_mean"] > thresholds["agent_gt_belief_ratio_mean"] else "PASS",
        "judge_noise_rate": "FAIL" if current["judge_noise_rate"] > thresholds["judge_noise_rate"] else "PASS",
        "transition_valid_rate": "FAIL" if current["transition_valid_rate"] < thresholds["transition_valid_rate"] else "PASS",
        "mean_meta_rate": "FAIL" if current["mean_meta_rate"] > thresholds["mean_meta_rate"] else "PASS",
    }

    significance = {
        "BC": _paired_significance(candidate_metric_case_rows, baseline_metric_case_rows, "BC"),
        "BD": _paired_significance(candidate_metric_case_rows, baseline_metric_case_rows, "BD"),
        "BF": _paired_significance(candidate_metric_case_rows, baseline_metric_case_rows, "BF"),
        "DC_acc": _paired_significance(candidate_metric_case_rows, baseline_metric_case_rows, "DC_acc"),
        "mean_support_rate": _paired_significance(candidate_agent_proxy_case_rows, baseline_agent_proxy_case_rows, "mean_support_rate"),
        "unsupported_belief_rate": _paired_significance(candidate_agent_proxy_case_rows, baseline_agent_proxy_case_rows, "unsupported_belief_rate"),
        "agent_gt_belief_ratio_mean": _paired_significance(candidate_agent_proxy_case_rows, baseline_agent_proxy_case_rows, "agent_gt_belief_ratio"),
    }

    coverage_delta = significance["BC"]["delta_mean"]
    fail_count = sum(1 for status in status_by_metric.values() if status == "FAIL")
    warn_count = sum(1 for status in status_by_metric.values() if status == "WARN")
    if coverage_delta > 0 and fail_count == 0:
        verdict = "PASS"
    elif coverage_delta > 0 and fail_count > 0:
        verdict = "FAIL"
    elif coverage_delta > 0 and warn_count > 0:
        verdict = "WARN"
    else:
        verdict = "WARN" if fail_count == 0 else "FAIL"

    return {
        "verdict": verdict,
        **current,
        "baseline": baseline,
        "thresholds": thresholds,
        "status_by_metric": status_by_metric,
        "significance": significance,
    }


def build_benchmark_summary(
    run_root: str,
    summary_output_path: Optional[str] = None,
    baseline_run_root: Optional[str] = None,
    guardrail_audit_summary_path: Optional[str] = None,
) -> Dict[str, Any]:
    root = Path(run_root)
    gt_proxy_summary = _load_json_or_empty(root / "gt_proxy" / "quality_summary.json")
    repeatability_summary = _load_json_or_empty(root / "gt_proxy" / "repeatability_summary.json")
    agent_proxy_summary = _load_json_or_empty(root / "agent_proxy" / "agent_proxy_summary.json")
    semantic_summary = _load_json_or_empty(root / "agent_proxy" / "semantic_summary.json")
    metrics_summary = _load_json_or_empty(root / "metrics" / "gt_metrics_summary.json")
    comparison_rows = _load_jsonl_or_empty(root / "compare" / "comparison.jsonl")
    metric_case_rows = _load_jsonl_or_empty(root / "metrics" / "gt_metrics_case.jsonl")
    agent_proxy_case_rows = _load_jsonl_or_empty(root / "agent_proxy" / "agent_proxy_case.jsonl")
    audit_summary = _load_json_or_empty(Path(guardrail_audit_summary_path)) if guardrail_audit_summary_path else {}

    metrics_overall = metrics_summary.get("metrics_overall") or {}
    benchmark_metrics = {
        key: float((metrics_overall.get(key) or {}).get("mean") or 0.0)
        for key in BENCHMARK_METRIC_KEYS
    }
    agent_proxy_case_rows = _attach_agent_gt_ratio(agent_proxy_case_rows, comparison_rows)
    derived_ratio_mean = _safe_mean([
        float(row.get("agent_gt_belief_ratio") or 0.0)
        for row in agent_proxy_case_rows
        if row.get("agent_gt_belief_ratio") is not None
    ])
    if ("agent_gt_belief_ratio_mean" not in agent_proxy_summary) or float(agent_proxy_summary.get("agent_gt_belief_ratio_mean") or 0.0) == 0.0:
        agent_proxy_summary = dict(agent_proxy_summary)
        agent_proxy_summary["agent_gt_belief_ratio_mean"] = derived_ratio_mean

    baseline_agent_summary: Dict[str, Any] = {}
    baseline_metric_case_rows: List[Dict[str, Any]] = []
    baseline_agent_proxy_case_rows: List[Dict[str, Any]] = []
    if baseline_run_root:
        baseline_root = Path(baseline_run_root)
        baseline_agent_summary = _load_json_or_empty(baseline_root / "agent_proxy" / "agent_proxy_summary.json")
        baseline_metric_case_rows = _load_jsonl_or_empty(baseline_root / "metrics" / "gt_metrics_case.jsonl")
        baseline_agent_proxy_case_rows = _load_jsonl_or_empty(baseline_root / "agent_proxy" / "agent_proxy_case.jsonl")
        baseline_comparison_rows = _load_jsonl_or_empty(baseline_root / "compare" / "comparison.jsonl")
        baseline_agent_proxy_case_rows = _attach_agent_gt_ratio(baseline_agent_proxy_case_rows, baseline_comparison_rows)
        if ("agent_gt_belief_ratio_mean" not in baseline_agent_summary) or float(baseline_agent_summary.get("agent_gt_belief_ratio_mean") or 0.0) == 0.0:
            baseline_agent_summary = dict(baseline_agent_summary)
            baseline_agent_summary["agent_gt_belief_ratio_mean"] = _safe_mean([
                float(row.get("agent_gt_belief_ratio") or 0.0)
                for row in baseline_agent_proxy_case_rows
                if row.get("agent_gt_belief_ratio") is not None
            ])
        baseline_audit_summary = _load_json_or_empty(baseline_root / "benchmark_summary" / "guardrail_audit_summary.json")
        if baseline_audit_summary and "baseline_judge_noise_rate" not in audit_summary:
            audit_summary["baseline_judge_noise_rate"] = baseline_audit_summary.get("judge_noise_rate")

    summary = {
        "gt": {
            "proxy_summary": gt_proxy_summary,
            "repeatability_summary": repeatability_summary,
        },
        "agent": {
            "proxy_summary": agent_proxy_summary,
            "semantic_summary": semantic_summary,
        },
        "benchmark": {
            "metrics": benchmark_metrics,
            **_comparison_aggregates(comparison_rows),
        },
        "guardrails": _build_guardrail_section(
            agent_summary=agent_proxy_summary,
            comparison_rows=comparison_rows,
            candidate_agent_proxy_case_rows=agent_proxy_case_rows,
            baseline_agent_summary=baseline_agent_summary,
            baseline_agent_proxy_case_rows=baseline_agent_proxy_case_rows,
            audit_summary=audit_summary,
            candidate_metric_case_rows=metric_case_rows,
            baseline_metric_case_rows=baseline_metric_case_rows,
        ),
    }
    if summary_output_path:
        write_json(summary_output_path, summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build unified benchmark summary.")
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--summary_output", required=True)
    parser.add_argument("--baseline_run_root", default=None)
    parser.add_argument("--guardrail_audit_summary", default=None)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    summary = build_benchmark_summary(
        run_root=args.run_root,
        summary_output_path=args.summary_output,
        baseline_run_root=args.baseline_run_root,
        guardrail_audit_summary_path=args.guardrail_audit_summary,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
