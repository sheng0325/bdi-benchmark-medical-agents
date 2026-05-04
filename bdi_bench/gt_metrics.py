"""GT Metrics Calculator - Step 4 of the 4-step pipeline.

计算 20 项 BDI 指标：
- 原有 16 项（EC, BV, BR, DC, DCR, DS, DD, GC, IT, IP, ID_H, PSE, HC, PB, NAPP, SBO）
- 新增 4 项（BC, BD, BF, DC_acc）

新增指标定义：
- BC (Belief Coverage): 被正确识别的 GT belief 比例
- BD (Desire Coverage): 被正确识别的 GT desire 比例
- BF (Belief Gap): 未覆盖的 GT belief 比例 = 1 - BC
- DC_acc (Diagnosis Correctness): 最终诊断是否正确
"""

import json
import re
from collections import defaultdict
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .io_utils import iter_jsonl, write_json, write_jsonl
from .metrics import METRIC_KEYS, _aggregate_numeric, _compute_case_metrics


GT_METRIC_KEYS: List[str] = METRIC_KEYS + ["BC", "BD", "BF", "DC_acc"]

DIAGNOSIS_KEYS: Tuple[str, ...] = (
    "Most Likely Diagnosis",
    "Final Diagnosis",
    "Most Likely",
    "Unified Diagnostic Statement",
)


def _normalize_diagnosis_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(key).lower()).strip()


def _strip_markdown(text: str) -> str:
    out = str(text or "").strip()
    out = re.sub(r"^\s*(?:[-*+•]|\d+[.)])\s+", "", out)
    out = out.replace("**", "").replace("__", "").replace("`", "")
    out = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out.strip(" \t\r\n\"'")


def _candidate_from_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return _strip_markdown(value)
    if isinstance(value, list):
        for item in value:
            candidate = _candidate_from_value(item)
            if candidate:
                return candidate
        return ""
    if isinstance(value, dict):
        candidate, _ = _extract_diagnosis_from_json_obj(value)
        return candidate
    return _strip_markdown(str(value))


def _extract_diagnosis_from_json_obj(obj: Any) -> Tuple[str, str]:
    wanted = {_normalize_diagnosis_key(key): key for key in DIAGNOSIS_KEYS}

    if isinstance(obj, dict):
        for raw_key, value in obj.items():
            normalized = _normalize_diagnosis_key(raw_key)
            if normalized in wanted:
                candidate = _candidate_from_value(value)
                if candidate:
                    return candidate, wanted[normalized]

        for value in obj.values():
            candidate, source_key = _extract_diagnosis_from_json_obj(value)
            if candidate:
                return candidate, source_key

    if isinstance(obj, list):
        for item in obj:
            candidate, source_key = _extract_diagnosis_from_json_obj(item)
            if candidate:
                return candidate, source_key

    return "", ""


def _extract_diagnosis_from_json_blocks(content: str) -> Tuple[str, str]:
    for match in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.I | re.S):
        block = match.group(1)
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            continue
        candidate, source_key = _extract_diagnosis_from_json_obj(obj)
        if candidate:
            return candidate, "json:{}".format(source_key)
    return "", ""


def _line_label_match(line: str) -> Optional[re.Match]:
    labels = (
        r"final\s+diagnosis(?:\s*\([^)]*\))?",
        r"most\s+likely\s+diagnosis",
        r"most\s+likely",
        r"unified\s+diagnostic\s+statement",
    )
    pattern = (
        r"^\s*(?:[#>]+\s*)?(?:[-*+•]|\d+[.)])?\s*"
        r"(?:\*\*)?\s*(?P<label>{})\s*(?:\*\*)?\s*[:：]\s*(?:\*\*)?\s*(?P<value>.*)$"
    ).format("|".join(labels))
    return re.match(pattern, line, re.I)


def _extract_diagnosis_from_markdown(content: str) -> Tuple[str, str]:
    lines = str(content or "").splitlines()
    for idx, line in enumerate(lines):
        match = _line_label_match(line)
        if not match:
            continue

        value = _strip_markdown(match.group("value"))
        if not value:
            for next_line in lines[idx + 1 :]:
                value = _strip_markdown(next_line)
                if value:
                    break

        if value:
            label = _strip_markdown(match.group("label")).lower()
            return value, "markdown:{}".format(label)

    return "", ""


def _extract_final_diagnosis_candidate(trace: Dict) -> Tuple[str, str]:
    for turn in reversed(trace.get("turns") or []):
        sender_id = str(turn.get("sender_id") or "").lower()
        sender_role = str(turn.get("sender_role") or "").lower()
        if sender_id == "admin" or sender_role == "admin":
            continue

        content = str(turn.get("content") or "")
        if not content.strip():
            continue

        candidate, source = _extract_diagnosis_from_json_blocks(content)
        if candidate:
            return candidate, "turn:{}:{}".format(turn.get("turn_id", ""), source)

        candidate, source = _extract_diagnosis_from_markdown(content)
        if candidate:
            return candidate, "turn:{}:{}".format(turn.get("turn_id", ""), source)

    return "", ""


def _diagnosis_match_method(ground_truth: str, candidate: str) -> str:
    gt = _normalize_diagnosis_text(ground_truth)
    cand = _normalize_diagnosis_text(candidate)
    if not gt:
        return "missing_ground_truth"
    if not cand:
        return "missing_candidate"

    if gt == cand:
        return "exact"

    if gt in cand or cand in gt:
        return "substring"

    gt_words = set(gt.split())
    cand_words = set(cand.split())
    if gt_words and cand_words:
        overlap = len(gt_words & cand_words) / max(len(gt_words), len(cand_words))
        if overlap >= 0.8:
            return "word_overlap"

    return "no_match"


def _normalize_diagnosis_format_text(text: str) -> str:
    out = _normalize_diagnosis_text(text)
    out = re.sub(r"[^a-z0-9]+", " ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _diagnosis_fixed_format_match_method(ground_truth: str, candidate: str) -> str:
    """Return deterministic diagnosis match method, or empty string when LLM is needed."""
    gt = _normalize_diagnosis_text(ground_truth)
    cand = _normalize_diagnosis_text(candidate)
    if not gt:
        return "missing_ground_truth"
    if not cand:
        return "missing_candidate"
    if gt == cand:
        return "exact"
    if _normalize_diagnosis_format_text(gt) == _normalize_diagnosis_format_text(cand):
        return "normalized_exact"
    return ""


def _normalize_diagnosis_text(text: str) -> str:
    out = str(text or "").lower().strip()
    out = re.sub(r"\s*\(repeated\)\s*", " ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _evaluate_diagnosis(trace: Dict, comparison: Dict) -> Dict[str, Any]:
    ground_truth = str(comparison.get("ground_truth") or "").strip()
    candidate, source = _extract_final_diagnosis_candidate(trace)
    semantic_eval = comparison.get("diagnosis_comparison") or {}
    if semantic_eval:
        return {
            "ground_truth": ground_truth,
            "final_diagnosis_candidate": str(
                semantic_eval.get("final_diagnosis_candidate") or candidate
            ),
            "candidate_source": str(semantic_eval.get("candidate_source") or source),
            "match_method": str(semantic_eval.get("match_method") or "missing_candidate"),
            "match_score": int(semantic_eval.get("match_score") or 0),
        }
    match_method = _diagnosis_match_method(ground_truth, candidate)
    return {
        "ground_truth": ground_truth,
        "final_diagnosis_candidate": candidate,
        "candidate_source": source,
        "match_method": match_method,
        "match_score": 5 if match_method in {"exact", "substring", "word_overlap"} else 0,
    }


def _compute_dc_acc(trace: Dict, comparison: Dict) -> float:
    """
    Compute DC_acc: Diagnosis Correctness.

    DC_acc = 1 if final diagnosis matches ground truth, else 0
    """
    diagnosis_eval = _evaluate_diagnosis(trace, comparison)
    return round(float(diagnosis_eval.get("match_score", 0)) / 5.0, 6)


def _compute_gt_metrics(trace: Dict, comparison: Dict) -> Dict[str, Any]:
    """
    Compute all 20 metrics for a single case.

    Combines:
    - 16 original metrics from _compute_case_metrics
    - 4 new GT comparison metrics (BC, BD, BF, DC_acc)
    """
    original_metrics = _compute_case_metrics(trace)

    comparison_metrics = comparison.get("metrics") or {}

    bc = float(comparison_metrics.get("BC", 0.0))
    bd = float(comparison_metrics.get("BD", 0.0))
    bf = float(comparison_metrics.get("BF", 1.0 - bc))
    diagnosis_eval = _evaluate_diagnosis(trace, comparison)
    dc_acc = float(diagnosis_eval.get("match_score", 0)) / 5.0

    all_metrics = dict(original_metrics.get("metrics", {}))
    all_metrics["BC"] = round(bc, 6)
    all_metrics["BD"] = round(bd, 6)
    all_metrics["BF"] = round(bf, 6)
    all_metrics["DC_acc"] = round(dc_acc, 6)

    result = {
        **original_metrics,
        "ground_truth": comparison.get("ground_truth", ""),
        "metrics": all_metrics,
        "diagnosis_evaluation": diagnosis_eval,
        "gt_comparison": {
            "ground_truth": comparison.get("ground_truth", ""),
            "gt_belief_count": comparison.get("gt_belief_count", 0),
            "agent_belief_count": comparison.get("agent_belief_count", 0),
            "matched_beliefs": int(bc * comparison.get("gt_belief_count", 0)),
            "gt_desire_count": comparison.get("gt_desire_count", 0),
            "agent_desire_count": comparison.get("agent_desire_count", 0),
            "matched_desires": int(bd * comparison.get("gt_desire_count", 0)),
        },
    }

    return result


def _aggregate_gt_metrics(case_rows: Sequence[Dict]) -> Dict:
    """Aggregate GT metrics with mean/std/min/max."""
    summary: Dict[str, Dict[str, float]] = {}
    for key in GT_METRIC_KEYS:
        values = [float(row.get("metrics", {}).get(key, 0.0)) for row in case_rows]
        summary[key] = {
            "mean": round(mean(values), 6) if values else 0.0,
            "std": round(pstdev(values), 6) if len(values) > 1 else 0.0,
            "min": round(min(values), 6) if values else 0.0,
            "max": round(max(values), 6) if values else 0.0,
        }
    return summary


def _group_key(row: Dict) -> str:
    """Group key: architecture|stage|model"""
    return "{}|{}|{}".format(
        row.get("architecture", ""),
        row.get("stage", ""),
        row.get("model", ""),
    )


def evaluate_gt_metrics(
    agent_traces_path: str,
    comparison_path: str,
    case_output_path: str,
    summary_output_path: str,
    batch_start: int = 0,
    batch_size: int = 0,
) -> Dict[str, Any]:
    """
    Main entry point for GT metrics evaluation.

    Args:
        agent_traces_path: Path to agent traces JSONL
        comparison_path: Path to BDI comparison JSONL
        case_output_path: Path to output case-level metrics JSONL
        summary_output_path: Path to output summary JSON
        batch_start: Start index for batch processing (0-based, inclusive)
        batch_size: Number of traces in this batch (0 = all remaining after batch_start)

    Returns:
        Summary dict
    """
    traces = list(iter_jsonl(agent_traces_path))
    if batch_start > 0:
        traces = traces[batch_start:]
    if batch_size > 0:
        traces = traces[:batch_size]

    comparison_map = {}
    for row in iter_jsonl(comparison_path):
        key = "{}|{}".format(row.get("case_id"), row.get("stage"))
        comparison_map[key] = row

    case_rows = []
    matched_traces = 0
    unmatched_traces = 0

    for idx, trace in enumerate(traces):
        case_id = str(trace.get("case_id") or "")
        stage = str(trace.get("stage") or "inital")
        key = "{}|{}".format(case_id, stage)

        comparison = comparison_map.get(key)
        if not comparison:
            unmatched_traces += 1
            continue

        matched_traces += 1
        case_row = _compute_gt_metrics(trace, comparison)
        case_row["_original_index"] = trace.get("_original_index", batch_start + idx)
        case_rows.append(case_row)

    write_jsonl(case_output_path, case_rows)

    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for row in case_rows:
        grouped[_group_key(row)].append(row)

    summary = {
        "input": {
            "agent_traces_path": agent_traces_path,
            "comparison_path": comparison_path,
            "case_output_path": case_output_path,
        },
        "totals": {
            "cases": len(case_rows),
            "matched_traces": matched_traces,
            "unmatched_traces": unmatched_traces,
            "short_trace_cases": sum(1 for r in case_rows if r.get("short_trace")),
            "avg_turns_per_case": round(
                mean([r.get("turn_count", 0) for r in case_rows]), 6
            )
            if case_rows
            else 0.0,
        },
        "metrics_overall": _aggregate_gt_metrics(case_rows),
        "metrics_by_group": {
            key: {
                "cases": len(rows),
                "metrics": _aggregate_gt_metrics(rows),
            }
            for key, rows in grouped.items()
        },
        "metrics_per_case": [
            {
                "case_id": row.get("case_id"),
                "ground_truth": row.get("ground_truth", ""),
                "stage": row.get("stage"),
                "model": row.get("model"),
                "architecture": row.get("architecture"),
                "turn_count": row.get("turn_count"),
                "agent_count": row.get("agent_count"),
                "metrics": row.get("metrics"),
                "diagnosis_evaluation": row.get("diagnosis_evaluation"),
                "gt_comparison": row.get("gt_comparison"),
            }
            for row in case_rows
        ],
    }

    write_json(summary_output_path, summary)
    return summary


def run_gt_metrics_evaluation(
    agent_traces_path: str = "output/agent_traces.jsonl",
    comparison_path: str = "output/gt_bdi/comparison.jsonl",
    case_output_path: str = "output/gt_bdi/gt_metrics_case.jsonl",
    summary_output_path: str = "output/gt_bdi/gt_metrics_summary.json",
) -> Dict[str, Any]:
    """
    Convenience wrapper for GT metrics evaluation.
    """
    return evaluate_gt_metrics(
        agent_traces_path=agent_traces_path,
        comparison_path=comparison_path,
        case_output_path=case_output_path,
        summary_output_path=summary_output_path,
    )
