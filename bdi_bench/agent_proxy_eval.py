"""Intrinsic agent extraction proxy metrics and aggregation."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence

from .agent_turns import is_prompt_turn
from .audit import REQUIRED_VERIFIED_FIELDS
from .constants import ALLOWED_TRANSITIONS, OTHER_INTENTION_LABEL
from .io_utils import iter_jsonl, write_json, write_jsonl


def _schema_valid(row: Dict[str, Any]) -> bool:
    return all(field in row for field in REQUIRED_VERIFIED_FIELDS)


def _safe_rate(num: float, den: float) -> float:
    return (num / den) if den else 0.0


def _group_key(row: Dict[str, Any]) -> str:
    return "{}|{}".format(row.get("case_id"), row.get("stage"))


def _aggregate_case_metrics(
    verified_rows: Sequence[Dict[str, Any]],
    semantic_case: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    total_turns = len(verified_rows)
    schema_valid = sum(1 for row in verified_rows if _schema_valid(row))
    parser_success = sum(1 for row in verified_rows if str(row.get("parser_status") or "") == "success")
    retry_sum = sum(int(row.get("retry_count") or 0) for row in verified_rows)
    json_repair_count = sum(1 for row in verified_rows if bool(row.get("json_repair_applied")))

    total_beliefs = 0
    linked_beliefs = 0
    supported_count = 0
    partial_count = 0
    unsupported_count = 0
    verification_scores: List[float] = []
    raw_total = 0
    kept_total = 0
    drop_reasons = Counter()
    intention_labels: List[str] = []

    for row in verified_rows:
        beliefs = row.get("beliefs") or []
        total_beliefs += len(beliefs)
        raw_total += int(row.get("belief_count_raw") or len(beliefs))
        kept_total += int(row.get("belief_count_kept") or len(beliefs))
        drop_reasons.update(row.get("belief_drop_reason_counts") or {})
        intents = row.get("intentions") or []
        if intents:
            label = str((intents[0] or {}).get("intention_label") or "")
            if label:
                intention_labels.append(label)
        for belief in beliefs:
            if belief.get("verified_evidence_ids"):
                linked_beliefs += 1
            label = str(belief.get("belief_support") or "").strip().lower()
            if label == "supported":
                supported_count += 1
            elif label == "partial":
                partial_count += 1
            elif label == "unsupported":
                unsupported_count += 1
            try:
                verification_scores.append(float(belief.get("verification_score")))
            except Exception:
                pass

    valid_transitions = 0
    invalid_transitions = 0
    for idx in range(1, len(intention_labels)):
        prev_label = intention_labels[idx - 1]
        curr_label = intention_labels[idx]
        if prev_label == OTHER_INTENTION_LABEL or curr_label == OTHER_INTENTION_LABEL:
            invalid_transitions += 1
        elif (prev_label, curr_label) in ALLOWED_TRANSITIONS:
            valid_transitions += 1
        else:
            invalid_transitions += 1

    semantic_belief_rows = (semantic_case or {}).get("belief_evaluations") or []
    original_indices = [
        int(row["_original_index"])
        for row in verified_rows
        if str(row.get("_original_index", "")).isdigit()
    ]
    semantic_original_index = (semantic_case or {}).get("_original_index")
    if str(semantic_original_index).isdigit():
        original_index = int(semantic_original_index)
    elif original_indices:
        original_index = min(original_indices)
    else:
        original_index = None
    out = {
        "case_id": verified_rows[0].get("case_id") if verified_rows else (semantic_case or {}).get("case_id"),
        "stage": verified_rows[0].get("stage") if verified_rows else (semantic_case or {}).get("stage"),
        "schema_valid_rate": round(_safe_rate(schema_valid, total_turns), 6),
        "parser_success_rate": round(_safe_rate(parser_success, total_turns), 6),
        "retry_avg_per_turn": round(_safe_rate(retry_sum, total_turns), 6),
        "json_repair_rate": round(_safe_rate(json_repair_count, total_turns), 6),
        "evidence_link_rate": round(_safe_rate(linked_beliefs, total_beliefs), 6),
        "supported_belief_rate": round(_safe_rate(supported_count, total_beliefs), 6),
        "partial_belief_rate": round(_safe_rate(partial_count, total_beliefs), 6),
        "unsupported_belief_rate": round(_safe_rate(unsupported_count, total_beliefs), 6),
        "mean_verification_score": round(mean(verification_scores), 6) if verification_scores else 0.0,
        "raw_belief_mean": round(_safe_rate(raw_total, total_turns), 6),
        "kept_belief_mean": round(_safe_rate(kept_total, total_turns), 6),
        "belief_drop_rate": round(_safe_rate(raw_total - kept_total, raw_total), 6),
        "meta_belief_drop_rate": round(_safe_rate(drop_reasons.get("meta_belief", 0), raw_total), 6),
        "low_overlap_drop_rate": round(_safe_rate(drop_reasons.get("low_overlap", 0), raw_total), 6),
        "transition_valid_rate": round(_safe_rate(valid_transitions, valid_transitions + invalid_transitions), 6),
        "intention_other_rate": round(
            _safe_rate(sum(1 for label in intention_labels if label == OTHER_INTENTION_LABEL), len(intention_labels)),
            6,
        ),
        "mean_support_rate": round(mean([row.get("supported_by_evidence", 0) for row in semantic_belief_rows]), 6)
        if semantic_belief_rows
        else 0.0,
        "mean_atomic_rate": round(mean([row.get("atomic", 0) for row in semantic_belief_rows]), 6)
        if semantic_belief_rows
        else 0.0,
        "mean_meta_rate": round(mean([row.get("meta_belief", 0) for row in semantic_belief_rows]), 6)
        if semantic_belief_rows
        else 0.0,
        "mean_external_knowledge_rate": round(
            mean([row.get("requires_external_knowledge", 0) for row in semantic_belief_rows]), 6
        )
        if semantic_belief_rows
        else 0.0,
        "mean_clinically_significant_rate": round(
            mean([row.get("clinically_significant", 0) for row in semantic_belief_rows]), 6
        )
        if semantic_belief_rows
        else 0.0,
        "mean_intention_reasonableness_score": round(
            float((semantic_case or {}).get("intention_reasonableness_score") or 0.0), 6
        ),
        "agent_gt_belief_ratio": None,
    }
    if original_index is not None:
        out["_original_index"] = original_index
    return out


def _summarize_case_rows(case_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    summary = {"cases": len(case_rows)}
    metric_keys = [
        "schema_valid_rate",
        "parser_success_rate",
        "retry_avg_per_turn",
        "json_repair_rate",
        "evidence_link_rate",
        "supported_belief_rate",
        "partial_belief_rate",
        "unsupported_belief_rate",
        "mean_verification_score",
        "raw_belief_mean",
        "kept_belief_mean",
        "belief_drop_rate",
        "meta_belief_drop_rate",
        "low_overlap_drop_rate",
        "transition_valid_rate",
        "intention_other_rate",
        "mean_support_rate",
        "mean_atomic_rate",
        "mean_meta_rate",
        "mean_external_knowledge_rate",
        "mean_clinically_significant_rate",
        "mean_intention_reasonableness_score",
    ]
    for key in metric_keys:
        summary[key] = round(mean([float(row.get(key) or 0.0) for row in case_rows]), 6) if case_rows else 0.0
    summary["agent_gt_belief_ratio_mean"] = round(
        mean([float(row.get("agent_gt_belief_ratio") or 0.0) for row in case_rows if row.get("agent_gt_belief_ratio") is not None]),
        6,
    ) if any(row.get("agent_gt_belief_ratio") is not None for row in case_rows) else 0.0
    return summary


def evaluate_agent_proxy(
    verified_path: str,
    semantic_case_path: str,
    case_output_path: Optional[str] = None,
    summary_output_path: Optional[str] = None,
) -> Dict[str, Any]:
    verified_by_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in iter_jsonl(verified_path):
        if is_prompt_turn(row):
            continue
        verified_by_case[_group_key(row)].append(row)
    semantic_by_case = {_group_key(row): row for row in iter_jsonl(semantic_case_path)}

    keys = sorted(set(verified_by_case.keys()) | set(semantic_by_case.keys()))
    case_rows = [
        _aggregate_case_metrics(verified_rows=verified_by_case.get(key, []), semantic_case=semantic_by_case.get(key))
        for key in keys
    ]
    summary = _summarize_case_rows(case_rows)
    if case_output_path:
        write_jsonl(case_output_path, case_rows)
    if summary_output_path:
        write_json(summary_output_path, summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate intrinsic agent extraction proxy metrics.")
    parser.add_argument("--verified", required=True)
    parser.add_argument("--semantic_case", required=True)
    parser.add_argument("--case_output", required=True)
    parser.add_argument("--summary_output", required=True)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    summary = evaluate_agent_proxy(
        verified_path=args.verified,
        semantic_case_path=args.semantic_case,
        case_output_path=args.case_output,
        summary_output_path=args.summary_output,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
