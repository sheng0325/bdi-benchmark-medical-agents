"""Cluster-aware GT vs agent comparison for benchmark v2."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tqdm import tqdm

from .io_utils import iter_jsonl, write_jsonl
from .llm_client import LLMConfig, generate_json, load_llm_config_by_tag
from .prompt_templates import (
    LLM_JUDGE_SYSTEM_PROMPT,
    build_cluster_match_judge_prompt,
    build_intention_soft_alignment_judge_prompt,
    build_llm_desire_match_judge_prompt,
    build_llm_diagnosis_judge_prompt,
)
from .gt_metrics import (
    _diagnosis_fixed_format_match_method,
    _extract_final_diagnosis_candidate,
)


_IMPORTANCE_WEIGHT = {"critical": 3, "major": 2, "minor": 1}


def _importance_weight(importance: str) -> int:
    return int(_IMPORTANCE_WEIGHT.get(str(importance or "").strip().lower(), 1))


def _judge_cluster(
    gt_cluster: Dict[str, Any],
    reasoning_steps: Sequence[Dict[str, Any]],
    model_cfg: LLMConfig,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    prompt = build_cluster_match_judge_prompt(
        clinical_meaning=str(gt_cluster.get("clinical_meaning") or ""),
        atomic_findings=[str(item) for item in (gt_cluster.get("atomic_findings") or [])],
        expected_handling=[str(item) for item in (gt_cluster.get("expected_handling") or [])],
        reasoning_steps=list(reasoning_steps),
    )
    result, meta = generate_json(
        prompt=prompt,
        schema_name="cluster_match_judge",
        model_cfg=model_cfg,
        system_prompt=LLM_JUDGE_SYSTEM_PROMPT,
    )
    if result is None:
        result = {}
    return result, meta


def _judge_desire(
    gt_desire: Dict[str, Any],
    agent_desire_candidates: Sequence[Dict[str, Any]],
    model_cfg: LLMConfig,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    prompt = build_llm_desire_match_judge_prompt(
        gt_desire=gt_desire,
        agent_desire_candidates=list(agent_desire_candidates),
    )
    result, meta = generate_json(
        prompt=prompt,
        schema_name="desire_match_judge",
        model_cfg=model_cfg,
        system_prompt=LLM_JUDGE_SYSTEM_PROMPT,
    )
    if result is None:
        result = {}
    return result, meta


def _judge_diagnosis(
    ground_truth: str,
    agent_trace: Optional[Dict[str, Any]],
    model_cfg: LLMConfig,
) -> Tuple[Dict[str, Any], int]:
    if not agent_trace:
        return {}, 0

    candidate, source = _extract_final_diagnosis_candidate(agent_trace)
    fixed_method = _diagnosis_fixed_format_match_method(ground_truth, candidate)
    if fixed_method:
        score = 5 if fixed_method in {"exact", "normalized_exact"} else 0
        return {
            "ground_truth": ground_truth,
            "final_diagnosis_candidate": candidate,
            "candidate_source": source,
            "match_method": fixed_method,
            "match_score": score,
        }, 0

    prompt = build_llm_diagnosis_judge_prompt(
        ground_truth=ground_truth,
        candidate_diagnosis=candidate,
    )
    result, _meta = generate_json(
        prompt=prompt,
        schema_name="diagnosis_judge",
        model_cfg=model_cfg,
        system_prompt=LLM_JUDGE_SYSTEM_PROMPT,
    )
    score = 0
    if result is not None and isinstance(result.get("score"), (int, float)):
        score = int(result.get("score"))
    return {
        "ground_truth": ground_truth,
        "final_diagnosis_candidate": candidate,
        "candidate_source": source,
        "match_method": "llm_semantic" if candidate else "missing_candidate",
        "match_score": score,
        "brief_reason": str((result or {}).get("reason") or ""),
    }, 1


def _judge_intention_soft_alignment(
    gt_intentions: Sequence[Dict[str, Any]],
    reasoning_steps: Sequence[Dict[str, Any]],
    model_cfg: LLMConfig,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not gt_intentions and not reasoning_steps:
        return {
            "alignment_score": 0.0,
            "matched_pairs": [],
            "missed_gt_intentions": [],
            "extra_agent_intentions": [],
            "brief_reason": "No GT or agent intentions were available.",
        }, {"error_type": None}

    prompt = build_intention_soft_alignment_judge_prompt(
        gt_intentions=list(gt_intentions),
        agent_reasoning_steps=list(reasoning_steps),
    )
    result, meta = generate_json(
        prompt=prompt,
        schema_name="intention_soft_alignment_judge",
        model_cfg=model_cfg,
        system_prompt=LLM_JUDGE_SYSTEM_PROMPT,
    )
    if result is None:
        result = {}

    try:
        score = float(result.get("alignment_score") or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    score = max(0.0, min(1.0, score))

    matched_pairs: List[Dict[str, Any]] = []
    for pair in result.get("matched_pairs") or []:
        if not isinstance(pair, dict):
            continue
        try:
            semantic_score = float(pair.get("semantic_score") or 0.0)
        except (TypeError, ValueError):
            semantic_score = 0.0
        matched_pairs.append(
            {
                "gt_index": int(pair.get("gt_index") or 0),
                "agent_index": int(pair.get("agent_index") or 0),
                "agent_step_id": str(pair.get("agent_step_id") or ""),
                "semantic_score": round(max(0.0, min(1.0, semantic_score)), 6),
                "reason": str(pair.get("reason") or ""),
            }
        )

    audit = {
        "alignment_score": round(score, 6),
        "matched_pairs": matched_pairs,
        "missed_gt_intentions": [
            int(item) for item in (result.get("missed_gt_intentions") or []) if str(item).strip()
        ],
        "extra_agent_intentions": [
            int(item) for item in (result.get("extra_agent_intentions") or []) if str(item).strip()
        ],
        "brief_reason": str(result.get("brief_reason") or ""),
    }
    return audit, meta


def _align_intentions(
    gt_intentions: Sequence[Dict[str, Any]],
    agent_intentions: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    gt_labels = [str(item.get("intention_label") or "other") for item in gt_intentions]
    agent_labels = [str(item.get("intention_label") or "other") for item in agent_intentions]

    if not gt_labels or not agent_labels:
        return {
            "gt_intentions": gt_labels,
            "agent_intentions": agent_labels,
            "aligned_pairs": [],
            "alignment_score": 0.0,
            "lcs_length": 0,
        }

    m, n = len(gt_labels), len(agent_labels)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if gt_labels[i - 1] == agent_labels[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    aligned_pairs: List[Dict[str, Any]] = []
    i, j = m, n
    while i > 0 and j > 0:
        if gt_labels[i - 1] == agent_labels[j - 1]:
            aligned_pairs.append(
                {
                    "gt_index": i - 1,
                    "agent_index": j - 1,
                    "intention_label": gt_labels[i - 1],
                }
            )
            i -= 1
            j -= 1
        elif dp[i - 1][j] > dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    aligned_pairs.reverse()

    lcs_length = dp[m][n]
    alignment_score = lcs_length / max(m, n) if max(m, n) else 0.0
    return {
        "gt_intentions": gt_labels,
        "agent_intentions": agent_labels,
        "aligned_pairs": aligned_pairs,
        "alignment_score": round(alignment_score, 6),
        "lcs_length": lcs_length,
    }


def _flatten_agent_desires(reasoning_steps: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for step in reasoning_steps:
        step_id = str(step.get("step_id") or "")
        for desire in step.get("desires") or []:
            if not isinstance(desire, dict):
                continue
            text = str(desire.get("text") or "").strip()
            if not text:
                continue
            out.append(
                {
                    "step_id": step_id,
                    "text": text,
                    "desire_type": str(desire.get("desire_type") or "other"),
                    "target_uncertainty": str(desire.get("target_uncertainty") or ""),
                    "target_cluster_ids": [
                        str(item)
                        for item in (desire.get("target_cluster_ids") or [])
                        if str(item).strip()
                    ],
                }
            )
    return out


def compare_gt_agent_clusters(
    gt_cluster_bdi: Dict[str, Any],
    reasoning_trace: Dict[str, Any],
    model_cfg: LLMConfig,
    agent_trace: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    gt_clusters = gt_cluster_bdi.get("gt_evidence_clusters") or []
    gt_desires = gt_cluster_bdi.get("gt_desires") or []
    gt_intentions = gt_cluster_bdi.get("gt_intentions") or []
    reasoning_steps = reasoning_trace.get("reasoning_steps") or []
    agent_desires = _flatten_agent_desires(reasoning_steps)
    agent_intentions = [
        {"intention_label": str(step.get("intention_label") or "other")}
        for step in reasoning_steps
    ]

    comparisons: List[Dict[str, Any]] = []
    matched_clusters = 0
    matched_weight = 0
    total_weight = 0
    l3_calls = 0

    matched_atomic: List[str] = []
    missing_atomic: List[str] = []
    total_atomic = 0

    for gt_cluster in gt_clusters:
        importance = str(gt_cluster.get("importance") or "major")
        weight = _importance_weight(importance)
        total_weight += weight

        result, _meta = _judge_cluster(gt_cluster=gt_cluster, reasoning_steps=reasoning_steps, model_cfg=model_cfg)
        l3_calls += 1
        matched = bool(result.get("matched"))
        if matched:
            matched_clusters += 1
            matched_weight += weight

        cluster_matched_atomic: List[str] = []
        for item in result.get("matched_atomic_findings") or []:
            text = str(item).strip()
            if text and text not in cluster_matched_atomic:
                cluster_matched_atomic.append(text)

        cluster_missing_atomic: List[str] = []
        for item in result.get("missing_atomic_findings") or []:
            text = str(item).strip()
            if text and text not in cluster_missing_atomic:
                cluster_missing_atomic.append(text)

        comparisons.append(
            {
                "cluster_id": str(gt_cluster.get("cluster_id") or ""),
                "clinical_meaning": str(gt_cluster.get("clinical_meaning") or ""),
                "importance": importance,
                "evidence_ids": [
                    str(item)
                    for item in (gt_cluster.get("evidence_ids") or [])
                    if str(item).strip()
                ],
                "matched": matched,
                "match_score": int(result.get("score") or 0),
                "matched_reasoning_step_ids": [
                    str(item)
                    for item in (result.get("matched_reasoning_step_ids") or [])
                    if str(item).strip()
                ],
                "matched_atomic_findings": cluster_matched_atomic,
                "missing_atomic_findings": cluster_missing_atomic,
                "brief_reason": str(result.get("brief_reason") or ""),
            }
        )

        for text in gt_cluster.get("atomic_findings") or []:
            total_atomic += 1
            norm = str(text).strip()
            if norm:
                if norm in cluster_matched_atomic and norm not in matched_atomic:
                    matched_atomic.append(norm)
                if norm in cluster_missing_atomic and norm not in missing_atomic:
                    missing_atomic.append(norm)

    desire_comparisons: List[Dict[str, Any]] = []
    matched_desires = 0
    for gt_desire in gt_desires:
        if not isinstance(gt_desire, dict):
            continue
        result, _meta = _judge_desire(
            gt_desire=gt_desire,
            agent_desire_candidates=agent_desires,
            model_cfg=model_cfg,
        )
        l3_calls += 1
        matched = bool(result.get("matched"))
        if matched:
            matched_desires += 1
        desire_comparisons.append(
            {
                "gt_desire_id": str(gt_desire.get("desire_id") or ""),
                "gt_desire": str(gt_desire.get("text") or ""),
                "gt_desire_type": str(gt_desire.get("desire_type") or "other"),
                "priority": str(gt_desire.get("priority") or "medium"),
                "matched": matched,
                "match_score": int(result.get("score") or 0),
                "matched_agent_desire": str(result.get("matched_agent_desire") or ""),
                "matched_reasoning_step_ids": [
                    str(item)
                    for item in (result.get("matched_reasoning_step_ids") or [])
                    if str(item).strip()
                ],
                "brief_reason": str(result.get("brief_reason") or ""),
            }
        )

    intention_alignment = _align_intentions(gt_intentions, agent_intentions)
    intention_soft_alignment_audit, _meta = _judge_intention_soft_alignment(
        gt_intentions=gt_intentions,
        reasoning_steps=reasoning_steps,
        model_cfg=model_cfg,
    )
    l3_calls += 1

    diagnosis_comparison, diagnosis_l3_calls = _judge_diagnosis(
        ground_truth=str(gt_cluster_bdi.get("ground_truth") or ""),
        agent_trace=agent_trace,
        model_cfg=model_cfg,
    )
    l3_calls += diagnosis_l3_calls

    atomic_coverage = (len(matched_atomic) / total_atomic) if total_atomic else 0.0
    bc = matched_clusters / len(gt_clusters) if gt_clusters else 0.0
    bf = 1.0 - bc if gt_clusters else 0.0
    bd = matched_desires / len(gt_desires) if gt_desires else 0.0
    wbc = matched_weight / total_weight if total_weight else 0.0
    it_align = float(intention_alignment.get("alignment_score", 0.0))
    it_align_soft = float(intention_soft_alignment_audit.get("alignment_score", 0.0))
    dc_acc = float(diagnosis_comparison.get("match_score", 0)) / 5.0 if diagnosis_comparison else 0.0

    return {
        "trace_id": str(reasoning_trace.get("trace_id") or (agent_trace or {}).get("trace_id") or ""),
        "run_id": str(reasoning_trace.get("run_id") or (agent_trace or {}).get("run_id") or ""),
        "case_id": str(gt_cluster_bdi.get("case_id") or reasoning_trace.get("case_id") or ""),
        "stage": str(gt_cluster_bdi.get("stage") or reasoning_trace.get("stage") or "inital"),
        "ground_truth": str(gt_cluster_bdi.get("ground_truth") or ""),
        "model": str(reasoning_trace.get("model") or ""),
        "architecture": str(reasoning_trace.get("architecture") or ""),
        "cluster_comparisons": comparisons,
        "desire_comparisons": desire_comparisons,
        "intention_alignment": intention_alignment,
        "intention_soft_alignment_audit": intention_soft_alignment_audit,
        "diagnosis_comparison": diagnosis_comparison,
        "metrics": {
            "BC": round(bc, 6),
            "BD": round(bd, 6),
            "BF": round(bf, 6),
            "WBC": round(wbc, 6),
            "IT_align": round(it_align, 6),
            "IT_align_soft": round(it_align_soft, 6),
            "DC_acc": round(dc_acc, 6),
            "cluster_coverage": round(bc, 6),
            "weighted_cluster_score": round(wbc, 6),
            "v2_primary_score": round(wbc, 6),
        },
        "atomic_coverage_audit": {
            "atomic_coverage": round(atomic_coverage, 6),
            "missing_atomic_findings": missing_atomic,
            "over_fragmentation_warning": False,
        },
        "l3_calls_total": l3_calls,
    }


def run_cluster_comparison(
    gt_cluster_path: str,
    reasoning_steps_path: str,
    output_path: str,
    config_list_path: str,
    model_tag: str,
    temperature: float = 0.0,
    request_interval_sec: float = 0.0,
    limit: Optional[int] = None,
    agent_traces_path: str = "",
) -> Dict[str, Any]:
    model_cfg = load_llm_config_by_tag(
        tag=model_tag,
        config_list_path=config_list_path,
        temperature=temperature,
        request_interval_sec=request_interval_sec,
    )

    gt_cluster_map = {
        "{}|{}".format(row.get("case_id"), row.get("stage")): row for row in iter_jsonl(gt_cluster_path)
    }
    reasoning_rows = list(iter_jsonl(reasoning_steps_path))
    if limit:
        reasoning_rows = reasoning_rows[:limit]

    agent_trace_map: Dict[str, Dict[str, Any]] = {}
    if agent_traces_path:
        for trace in iter_jsonl(agent_traces_path):
            key = "{}|{}".format(trace.get("case_id"), trace.get("stage"))
            agent_trace_map[key] = trace

    out_rows: List[Dict[str, Any]] = []
    matched_cases = 0
    skipped_cases = 0
    for row in tqdm(reasoning_rows, desc="Compare clusters", unit="case"):
        key = "{}|{}".format(row.get("case_id"), row.get("stage"))
        gt_cluster_bdi = gt_cluster_map.get(key)
        if gt_cluster_bdi is None:
            skipped_cases += 1
            continue
        matched_cases += 1
        out_rows.append(
            compare_gt_agent_clusters(
                gt_cluster_bdi,
                row,
                model_cfg,
                agent_trace=agent_trace_map.get(key),
            )
        )

    write_jsonl(output_path, out_rows)
    return {
        "gt_cluster_path": gt_cluster_path,
        "reasoning_steps_path": reasoning_steps_path,
        "output_path": output_path,
        "model_tag": model_tag,
        "model": model_cfg.model,
        "cases_compared": matched_cases,
        "cases_skipped": skipped_cases,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare GT clusters and agent reasoning steps for v2.")
    parser.add_argument("--gt_cluster_path", required=True)
    parser.add_argument("--reasoning_steps_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--config_list_path", required=True)
    parser.add_argument("--model_tag", required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--request_interval_sec", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--agent_traces_path", default="")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    summary = run_cluster_comparison(
        gt_cluster_path=args.gt_cluster_path,
        reasoning_steps_path=args.reasoning_steps_path,
        output_path=args.output_path,
        config_list_path=args.config_list_path,
        model_tag=args.model_tag,
        temperature=args.temperature,
        request_interval_sec=args.request_interval_sec,
        limit=args.limit if args.limit > 0 else None,
        agent_traces_path=args.agent_traces_path,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
