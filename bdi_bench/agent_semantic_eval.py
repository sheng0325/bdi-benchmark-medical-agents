"""Full-volume semantic evaluation for agent-extracted BDI traces."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence, Set

from tqdm import tqdm

from .agent_turns import agent_dialogue_turns, is_prompt_turn
from .constants import GT_COMPARISON_DEFAULTS, INTENTION_LABELS
from .gt_quality_eval import (
    _as_binary_flag,
    _as_unit_float,
    _belief_score_from_flags,
    _goal_alignment_score,
    _hard_check_case,
    _intention_coherence,
    _intention_ratios,
    _is_atomic,
    _is_clinically_significant,
    _is_meta_belief,
    _requires_external_knowledge,
    _selected_case_ids,
    _tokenize,
)
from .io_utils import iter_jsonl, write_json, write_jsonl
from .llm_client import LLMConfig, generate_json, load_llm_config_by_tag
from .llm_task_pool import PoolTask, resolve_key_tags, run_task_pool
from .prompt_templates import (
    GT_SEMANTIC_JUDGE_SYSTEM_PROMPT,
    build_agent_belief_semantic_judge_prompt,
    build_agent_intention_case_judge_prompt,
)


REQUIRED_VERIFIED_FIELDS = [
    "run_id",
    "case_id",
    "stage",
    "turn_id",
    "speaker_id",
    "speaker_role",
    "content",
    "model",
    "architecture",
    "beliefs",
    "desires",
    "intentions",
    "extract_confidence",
    "parser_status",
    "belief_support",
    "verified_evidence_ids",
    "verification_score",
    "retry_count",
    "json_repair_applied",
    "error_type",
]


def _load_judge_cfg(
    judge_mode: str,
    config_list_path: Optional[str],
    judge_model_tag: Optional[str],
    judge_request_interval_sec: float,
    judge_max_retries: int,
    judge_temperature: float,
) -> Optional[LLMConfig]:
    if judge_mode != "hybrid":
        return None
    if not config_list_path or not judge_model_tag:
        raise ValueError("Hybrid judge mode requires config_list_path and judge_model_tag.")
    return load_llm_config_by_tag(
        tag=judge_model_tag,
        config_list_path=config_list_path,
        temperature=judge_temperature,
        request_interval_sec=judge_request_interval_sec,
        max_retries=judge_max_retries,
    )


def _evidence_lookup(case: Dict[str, Any]) -> Dict[str, str]:
    return {
        str(ev.get("evidence_id")): str(ev.get("sentence_text") or "")
        for ev in (case.get("evidence_bank") or [])
        if str(ev.get("evidence_id") or "").strip()
    }


def _schema_valid(row: Dict[str, Any]) -> bool:
    return all(field in row for field in REQUIRED_VERIFIED_FIELDS)


def _verified_hard_check_case(
    case: Dict[str, Any],
    verified_rows: Sequence[Dict[str, Any]],
    trace: Dict[str, Any],
    max_beliefs_per_case: int,
) -> Dict[str, Any]:
    evidence_lookup = _evidence_lookup(case)
    reasons: List[str] = []

    agent_verified_rows = [row for row in verified_rows if not is_prompt_turn(row)]

    if not agent_verified_rows:
        reasons.append("missing_verified_rows")
    for row in agent_verified_rows:
        if not _schema_valid(row):
            reasons.append("missing_verified_fields")
        if str(row.get("parser_status") or "") != "success":
            reasons.append("parser_failure")
        for intention in row.get("intentions") or []:
            if str(intention.get("intention_label") or "") not in INTENTION_LABELS:
                reasons.append("invalid_intention_label")
        for belief in row.get("beliefs") or []:
            evidence_ids = [
                str(value)
                for value in (belief.get("verified_evidence_ids") or belief.get("candidate_evidence_ids") or [])
                if str(value).strip()
            ]
            if len(evidence_ids) < 1 or len(evidence_ids) > 2:
                reasons.append("invalid_evidence_id_count")
            if any(eid not in evidence_lookup for eid in evidence_ids):
                reasons.append("invalid_evidence_id")

    beliefs = []
    for turn in agent_dialogue_turns(trace.get("turns") or []):
        beliefs.extend((turn.get("bdi_state") or {}).get("beliefs_supported") or [])
        label = str(((turn.get("bdi_state") or {}).get("intention_label") or "")).strip()
        if label and label not in INTENTION_LABELS:
            reasons.append("invalid_intention_label")
    if len(beliefs) > max_beliefs_per_case:
        reasons.append("belief_count_exceeds_limit")
    return {
        "hard_fail": bool(reasons),
        "hard_fail_reasons": sorted(set(reasons)),
        "evidence_lookup": evidence_lookup,
    }


def _belief_support_score(text: str, evidence_sentences: Sequence[str]) -> float:
    belief_tokens = _tokenize(text)
    if not belief_tokens or not evidence_sentences:
        return 0.0
    belief_vocab = set(belief_tokens)
    scores = []
    for sentence in evidence_sentences:
        ev_vocab = set(_tokenize(sentence))
        if not ev_vocab:
            continue
        scores.append(len(belief_vocab & ev_vocab) / max(len(belief_vocab), 1))
    return max(scores) if scores else 0.0


def _verified_support_flag(belief: Dict[str, Any], support_score: float) -> int:
    label = str(belief.get("support_label") or "").strip().lower()
    if label == "supported":
        return 1
    return 1 if support_score >= 0.5 else 0


def _rule_belief_row(belief: Dict[str, Any], evidence_lookup: Dict[str, str]) -> Dict[str, Any]:
    evidence_ids = [str(value) for value in (belief.get("evidence_ids") or []) if str(value).strip()]
    evidence_sentences = [evidence_lookup[eid] for eid in evidence_ids if eid in evidence_lookup]
    support_score = _belief_support_score(str(belief.get("text") or ""), evidence_sentences)
    support = _verified_support_flag(belief, support_score)
    atomic = _is_atomic(str(belief.get("text") or ""))
    meta = _is_meta_belief(str(belief.get("text") or ""))
    external = _requires_external_knowledge(str(belief.get("text") or ""), support_score)
    significant = _is_clinically_significant(str(belief.get("text") or ""), support_score)
    return {
        "belief_id": str(belief.get("belief_id") or ""),
        "text": belief.get("text", ""),
        "evidence_ids": evidence_ids,
        "supported_by_evidence": support,
        "atomic": atomic,
        "meta_belief": meta,
        "requires_external_knowledge": external,
        "clinically_significant": significant,
        "support_overlap": round(support_score, 6),
        "belief_score": _belief_score_from_flags(support, atomic, meta, external, significant),
        "judge_method": "rule",
        "judge_confidence": None,
        "judge_reason": "rule_fallback",
        "judge_fallback": None,
    }


def _trace_beliefs(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    beliefs: List[Dict[str, Any]] = []
    for turn in agent_dialogue_turns(trace.get("turns") or []):
        beliefs.extend((turn.get("bdi_state") or {}).get("beliefs_supported") or [])
    return beliefs


def _trace_desires(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    desires: List[Dict[str, Any]] = []
    for turn in agent_dialogue_turns(trace.get("turns") or []):
        desires.extend((turn.get("bdi_state") or {}).get("desires") or [])
    return desires


def _trace_intentions(trace: Dict[str, Any]) -> List[Dict[str, str]]:
    intentions: List[Dict[str, str]] = []
    for turn in agent_dialogue_turns(trace.get("turns") or []):
        label = str(((turn.get("bdi_state") or {}).get("intention_label") or "")).strip()
        if label:
            intentions.append({"intention_label": label})
    return intentions


def _semantic_progress_total(traces: Sequence[Dict[str, Any]]) -> int:
    total = 0
    for trace in traces:
        # belief-level judge items + one case-level intention/workflow judge per case
        total += len(_trace_beliefs(trace)) + 1
    return total


def _judge_belief_row(
    belief: Dict[str, Any],
    case: Dict[str, Any],
    trace: Dict[str, Any],
    evidence_lookup: Dict[str, str],
    judge_cfg: Optional[LLMConfig],
    judge_max_retries: int,
) -> Dict[str, Any]:
    rule_row = _rule_belief_row(belief, evidence_lookup)
    if judge_cfg is None:
        return rule_row

    evidence_items = [
        {"evidence_id": eid, "sentence_text": evidence_lookup[eid]}
        for eid in rule_row["evidence_ids"]
        if eid in evidence_lookup
    ]
    prompt = build_agent_belief_semantic_judge_prompt(
        case_id=str(trace.get("case_id") or ""),
        stage=str(trace.get("stage") or ""),
        belief_text=str(belief.get("text") or ""),
        evidence_items=evidence_items,
        gold_goals=[str(goal) for goal in (case.get("gold_goals") or [])],
    )
    obj, meta = generate_json(
        prompt=prompt,
        schema_name="agent_belief_semantic_judge",
        model_cfg=judge_cfg,
        system_prompt=GT_SEMANTIC_JUDGE_SYSTEM_PROMPT,
        max_retries_override=judge_max_retries,
    )
    if obj is None:
        row = dict(rule_row)
        row["judge_reason"] = str(meta.get("error_type") or "judge_failed")
        row["judge_fallback"] = "rule"
        row["_judge_meta"] = {"calls": 1, "fallbacks": 1, "errors": [row["judge_reason"]]}
        return row

    support = _as_binary_flag(obj.get("supported_by_evidence"))
    atomic = _as_binary_flag(obj.get("atomic"))
    meta_belief = _as_binary_flag(obj.get("meta_belief"))
    external = _as_binary_flag(obj.get("requires_external_knowledge"))
    significant = _as_binary_flag(obj.get("clinically_significant"))
    confidence = _as_unit_float(obj.get("confidence"))
    reason = str(obj.get("reason_short") or "").strip()
    values = [support, atomic, meta_belief, external, significant, confidence]
    if any(value is None for value in values):
        row = dict(rule_row)
        row["judge_reason"] = "invalid_judge_payload"
        row["judge_fallback"] = "rule"
        row["_judge_meta"] = {"calls": 1, "fallbacks": 1, "errors": ["invalid_judge_payload"]}
        return row

    row = dict(rule_row)
    row.update(
        {
            "supported_by_evidence": int(support),
            "atomic": int(atomic),
            "meta_belief": int(meta_belief),
            "requires_external_knowledge": int(external),
            "clinically_significant": int(significant),
            "belief_score": _belief_score_from_flags(
                int(support), int(atomic), int(meta_belief), int(external), int(significant)
            ),
            "judge_method": "llm",
            "judge_confidence": confidence,
            "judge_reason": reason,
            "judge_fallback": None,
            "_judge_meta": {"calls": 1, "fallbacks": 0, "errors": []},
        }
    )
    return row


def _judge_intentions(
    case: Dict[str, Any],
    trace: Dict[str, Any],
    judge_cfg: Optional[LLMConfig],
    judge_max_retries: int,
) -> Dict[str, Any]:
    intentions = _trace_intentions(trace)
    ratios = _intention_ratios(intentions)
    fallback_score = _intention_coherence(intentions)
    fallback = {
        "score": fallback_score,
        "judge": {
            "method": "rule",
            "reason": "rule_transition_check",
            "issues": [],
            "valid_transition_ratio": ratios["transition_ratio"],
            "valid_label_ratio": ratios["valid_ratio"],
        },
        "_judge_meta": {"calls": 0, "fallbacks": 0, "errors": []},
    }
    if judge_cfg is None:
        return fallback

    prompt = build_agent_intention_case_judge_prompt(
        case_id=str(trace.get("case_id") or ""),
        stage=str(trace.get("stage") or ""),
        gold_goals=[str(goal) for goal in (case.get("gold_goals") or [])],
        intentions=intentions,
    )
    obj, meta = generate_json(
        prompt=prompt,
        schema_name="agent_intention_case_judge",
        model_cfg=judge_cfg,
        system_prompt=GT_SEMANTIC_JUDGE_SYSTEM_PROMPT,
        max_retries_override=judge_max_retries,
    )
    if obj is None:
        result = dict(fallback)
        result["judge"] = dict(result["judge"])
        result["judge"]["reason"] = str(meta.get("error_type") or "judge_failed")
        result["_judge_meta"] = {"calls": 1, "fallbacks": 1, "errors": [result["judge"]["reason"]]}
        return result

    score = _as_unit_float(obj.get("intention_reasonableness_score"))
    valid_transition_ratio = _as_unit_float(obj.get("valid_transition_ratio"))
    issues_obj = obj.get("issues")
    reason = str(obj.get("reason_short") or "").strip()
    if score is None or valid_transition_ratio is None or not isinstance(issues_obj, list):
        result = dict(fallback)
        result["judge"] = dict(result["judge"])
        result["judge"]["reason"] = "invalid_judge_payload"
        result["_judge_meta"] = {"calls": 1, "fallbacks": 1, "errors": ["invalid_judge_payload"]}
        return result

    return {
        "score": score,
        "judge": {
            "method": "llm",
            "reason": reason,
            "issues": [str(item) for item in issues_obj],
            "valid_transition_ratio": valid_transition_ratio,
            "valid_label_ratio": ratios["valid_ratio"],
        },
        "_judge_meta": {"calls": 1, "fallbacks": 0, "errors": []},
    }


def _agent_belief_fallback_row(rule_row: Dict[str, Any], error_type: str) -> Dict[str, Any]:
    row = dict(rule_row)
    row["judge_reason"] = str(error_type or "judge_failed")
    row["judge_fallback"] = "rule"
    row["_judge_meta"] = {"calls": 1, "fallbacks": 1, "errors": [row["judge_reason"]]}
    return row


def _agent_belief_row_from_payload(rule_row: Dict[str, Any], obj: Dict[str, Any]) -> Dict[str, Any]:
    support = _as_binary_flag(obj.get("supported_by_evidence"))
    atomic = _as_binary_flag(obj.get("atomic"))
    meta_belief = _as_binary_flag(obj.get("meta_belief"))
    external = _as_binary_flag(obj.get("requires_external_knowledge"))
    significant = _as_binary_flag(obj.get("clinically_significant"))
    confidence = _as_unit_float(obj.get("confidence"))
    reason = str(obj.get("reason_short") or "").strip()
    values = [support, atomic, meta_belief, external, significant, confidence]
    if any(value is None for value in values):
        return _agent_belief_fallback_row(rule_row, "invalid_judge_payload")
    row = dict(rule_row)
    row.update(
        {
            "supported_by_evidence": int(support),
            "atomic": int(atomic),
            "meta_belief": int(meta_belief),
            "requires_external_knowledge": int(external),
            "clinically_significant": int(significant),
            "belief_score": _belief_score_from_flags(
                int(support), int(atomic), int(meta_belief), int(external), int(significant)
            ),
            "judge_method": "llm",
            "judge_confidence": confidence,
            "judge_reason": reason,
            "judge_fallback": None,
            "_judge_meta": {"calls": 1, "fallbacks": 0, "errors": []},
        }
    )
    return row


def _agent_intention_rule_result(trace: Dict[str, Any]) -> Dict[str, Any]:
    intentions = _trace_intentions(trace)
    ratios = _intention_ratios(intentions)
    return {
        "score": _intention_coherence(intentions),
        "judge": {
            "method": "rule",
            "reason": "rule_transition_check",
            "issues": [],
            "valid_transition_ratio": ratios["transition_ratio"],
            "valid_label_ratio": ratios["valid_ratio"],
        },
        "_judge_meta": {"calls": 0, "fallbacks": 0, "errors": []},
    }


def _agent_intention_fallback_result(fallback: Dict[str, Any], error_type: str) -> Dict[str, Any]:
    result = dict(fallback)
    result["judge"] = dict(result["judge"])
    result["judge"]["reason"] = str(error_type or "judge_failed")
    result["_judge_meta"] = {"calls": 1, "fallbacks": 1, "errors": [result["judge"]["reason"]]}
    return result


def _agent_intention_result_from_payload(fallback: Dict[str, Any], obj: Dict[str, Any]) -> Dict[str, Any]:
    score = _as_unit_float(obj.get("intention_reasonableness_score"))
    valid_transition_ratio = _as_unit_float(obj.get("valid_transition_ratio"))
    issues_obj = obj.get("issues")
    reason = str(obj.get("reason_short") or "").strip()
    if score is None or valid_transition_ratio is None or not isinstance(issues_obj, list):
        return _agent_intention_fallback_result(fallback, "invalid_judge_payload")
    return {
        "score": score,
        "judge": {
            "method": "llm",
            "reason": reason,
            "issues": [str(item) for item in issues_obj],
            "valid_transition_ratio": valid_transition_ratio,
            "valid_label_ratio": fallback["judge"]["valid_label_ratio"],
        },
        "_judge_meta": {"calls": 1, "fallbacks": 0, "errors": []},
    }


def _summarize_case_rows(case_rows: Sequence[Dict[str, Any]], judge_model_tag: Optional[str]) -> Dict[str, Any]:
    belief_rows = [
        belief_row
        for case_row in case_rows
        for belief_row in (case_row.get("belief_evaluations") or [])
    ]
    judge_error_counts: Dict[str, int] = defaultdict(int)
    judge_calls = 0
    judge_fallback_count = 0
    for row in case_rows:
        judge_calls += int(row.get("judge_calls") or 0)
        judge_fallback_count += int(row.get("judge_fallback_count") or 0)
        for key, value in (row.get("judge_error_counts") or {}).items():
            judge_error_counts[str(key)] += int(value)
    return {
        "cases": len(case_rows),
        "hard_failed_cases": sum(1 for row in case_rows if row.get("hard_fail")),
        "mean_proxy_score": round(mean([row["proxy_score"] for row in case_rows]), 6) if case_rows else 0.0,
        "mean_belief_score": round(mean([row["belief_score"] for row in case_rows]), 6) if case_rows else 0.0,
        "mean_goal_alignment_score": round(mean([row["goal_alignment_score"] for row in case_rows]), 6) if case_rows else 0.0,
        "mean_intention_reasonableness_score": round(mean([row["intention_reasonableness_score"] for row in case_rows]), 6) if case_rows else 0.0,
        "mean_support_rate": round(mean([row["supported_by_evidence"] for row in belief_rows]), 6) if belief_rows else 0.0,
        "mean_atomic_rate": round(mean([row["atomic"] for row in belief_rows]), 6) if belief_rows else 0.0,
        "mean_meta_rate": round(mean([row["meta_belief"] for row in belief_rows]), 6) if belief_rows else 0.0,
        "mean_external_knowledge_rate": round(mean([row["requires_external_knowledge"] for row in belief_rows]), 6) if belief_rows else 0.0,
        "mean_clinically_significant_rate": round(mean([row["clinically_significant"] for row in belief_rows]), 6) if belief_rows else 0.0,
        "judge_calls": judge_calls,
        "judge_fallback_count": judge_fallback_count,
        "judge_error_counts": dict(sorted(judge_error_counts.items())),
        "judge_model_tag": judge_model_tag,
    }


def evaluate_agent_semantics(
    bdi_cases_path: str,
    verified_path: str,
    agent_traces_path: str,
    case_output_path: Optional[str] = None,
    summary_output_path: Optional[str] = None,
    judge_mode: str = "rule_only",
    config_list_path: Optional[str] = None,
    judge_model_tag: Optional[str] = None,
    judge_request_interval_sec: float = 0.0,
    judge_max_retries: int = 3,
    judge_temperature: float = 0.0,
    hard_fail_policy: str = "zero_score",
    max_beliefs_per_case: int = GT_COMPARISON_DEFAULTS["gt_max_beliefs"],
    case_ids_file: Optional[str] = None,
    batch_start: int = 0,
    batch_size: int = 0,
) -> Dict[str, Any]:
    if judge_mode not in {"rule_only", "hybrid"}:
        raise ValueError("Unsupported judge_mode: {}".format(judge_mode))

    case_index = {"{}|{}".format(row.get("case_id"), row.get("stage")): row for row in iter_jsonl(bdi_cases_path)}
    selected_case_ids = _selected_case_ids(case_ids_file, batch_start=batch_start, batch_size=batch_size)
    verified_by_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in iter_jsonl(verified_path):
        if is_prompt_turn(row):
            continue
        case_id = str(row.get("case_id") or "")
        if selected_case_ids is not None and case_id not in selected_case_ids:
            continue
        verified_by_case["{}|{}".format(row.get("case_id"), row.get("stage"))].append(row)

    judge_cfg = _load_judge_cfg(
        judge_mode=judge_mode,
        config_list_path=config_list_path,
        judge_model_tag=judge_model_tag,
        judge_request_interval_sec=judge_request_interval_sec,
        judge_max_retries=judge_max_retries,
        judge_temperature=judge_temperature,
    )

    selected_traces = []
    for original_index, trace in enumerate(iter_jsonl(agent_traces_path)):
        case_id = str(trace.get("case_id") or "")
        if selected_case_ids is not None and case_id not in selected_case_ids:
            continue
        trace = dict(trace)
        trace.setdefault("_original_index", original_index)
        selected_traces.append(trace)

    case_rows: List[Dict[str, Any]] = []
    progress_total = _semantic_progress_total(selected_traces)
    progress = tqdm(
        total=progress_total,
        desc="Agent semantic judge",
        unit="item",
        dynamic_ncols=True,
    )
    for trace in selected_traces:
        progress.set_postfix(
            case=str(trace.get("case_id") or ""),
            stage=str(trace.get("stage") or ""),
        )
        key = "{}|{}".format(trace.get("case_id"), trace.get("stage"))
        case = case_index.get(key) or {}
        verified_rows = verified_by_case.get(key, [])
        hard = _verified_hard_check_case(
            case=case,
            verified_rows=verified_rows,
            trace=trace,
            max_beliefs_per_case=max_beliefs_per_case,
        )
        evidence_lookup = hard.pop("evidence_lookup")
        effective_judge_cfg = None if hard["hard_fail"] else judge_cfg

        beliefs = _trace_beliefs(trace)
        belief_rows = []
        judge_calls = 0
        judge_fallback_count = 0
        judge_error_counts: Dict[str, int] = defaultdict(int)
        for belief in beliefs:
            belief_row = _judge_belief_row(
                belief=belief,
                case=case,
                trace=trace,
                evidence_lookup=evidence_lookup,
                judge_cfg=effective_judge_cfg,
                judge_max_retries=judge_max_retries,
            )
            meta = belief_row.pop("_judge_meta", {"calls": 0, "fallbacks": 0, "errors": []})
            judge_calls += int(meta.get("calls") or 0)
            judge_fallback_count += int(meta.get("fallbacks") or 0)
            for error in meta.get("errors") or []:
                judge_error_counts[str(error)] += 1
            belief_rows.append(belief_row)
            progress.update(1)

        belief_score = round(mean([row["belief_score"] for row in belief_rows]), 6) if belief_rows else 0.0
        goal_alignment_score = _goal_alignment_score(_trace_desires(trace), case.get("gold_goals") or [])
        intention_eval = _judge_intentions(
            case=case,
            trace=trace,
            judge_cfg=effective_judge_cfg,
            judge_max_retries=judge_max_retries,
        )
        intention_meta = intention_eval.pop("_judge_meta", {"calls": 0, "fallbacks": 0, "errors": []})
        judge_calls += int(intention_meta.get("calls") or 0)
        judge_fallback_count += int(intention_meta.get("fallbacks") or 0)
        for error in intention_meta.get("errors") or []:
            judge_error_counts[str(error)] += 1
        progress.update(1)

        intention_score = float(intention_eval["score"])
        proxy_score = round(0.7 * belief_score + 0.15 * goal_alignment_score + 0.15 * intention_score, 6)
        if hard["hard_fail"] and hard_fail_policy == "zero_score":
            proxy_score = 0.0

        case_rows.append(
            {
                "case_id": trace.get("case_id"),
                "stage": trace.get("stage"),
                "_original_index": trace.get("_original_index"),
                "belief_score": belief_score,
                "goal_alignment_score": goal_alignment_score,
                "intention_reasonableness_score": intention_score,
                "proxy_score": proxy_score,
                "belief_evaluations": belief_rows,
                "intention_judge": intention_eval["judge"],
                "hard_fail": hard["hard_fail"],
                "hard_fail_reasons": hard["hard_fail_reasons"],
                "judge_calls": judge_calls,
                "judge_fallback_count": judge_fallback_count,
                "judge_error_counts": dict(sorted(judge_error_counts.items())),
            }
        )
    progress.close()

    summary = _summarize_case_rows(
        case_rows=case_rows,
        judge_model_tag=judge_model_tag if judge_mode == "hybrid" else None,
    )
    if case_output_path:
        write_jsonl(case_output_path, case_rows)
    if summary_output_path:
        write_json(summary_output_path, summary)
    return summary


def evaluate_agent_semantics_pooled(
    bdi_cases_path: str,
    verified_path: str,
    agent_traces_path: str,
    case_output_path: Optional[str] = None,
    summary_output_path: Optional[str] = None,
    config_list_path: Optional[str] = None,
    key_tags: Optional[Sequence[str]] = None,
    key_file_path: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    judge_temperature: float = 0.0,
    hard_fail_policy: str = "zero_score",
    max_beliefs_per_case: int = GT_COMPARISON_DEFAULTS["gt_max_beliefs"],
    case_ids_file: Optional[str] = None,
    task_max_attempts: int = 5,
    retry_cooldown_initial: float = 10.0,
    retry_cooldown_max: float = 60.0,
    request_interval_sec: float = 0.5,
    progress_interval: float = 10.0,
    emit_progress: bool = True,
    log_path: Optional[str] = None,
) -> Dict[str, Any]:
    if not config_list_path:
        raise ValueError("config_list_path is required for pooled agent semantic judge.")
    tags = resolve_key_tags(key_tags=key_tags, key_file_path=key_file_path)
    if checkpoint_path is None:
        checkpoint_path = str(case_output_path or agent_traces_path) + ".semantic_judge_tasks.jsonl"

    case_index = {"{}|{}".format(row.get("case_id"), row.get("stage")): row for row in iter_jsonl(bdi_cases_path)}
    selected_case_ids = _selected_case_ids(case_ids_file, batch_start=0, batch_size=0)
    verified_by_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in iter_jsonl(verified_path):
        if is_prompt_turn(row):
            continue
        case_id = str(row.get("case_id") or "")
        if selected_case_ids is not None and case_id not in selected_case_ids:
            continue
        verified_by_case["{}|{}".format(row.get("case_id"), row.get("stage"))].append(row)

    contexts: List[Dict[str, Any]] = []
    tasks: List[PoolTask] = []
    for original_index, trace in enumerate(iter_jsonl(agent_traces_path)):
        case_id = str(trace.get("case_id") or "")
        if selected_case_ids is not None and case_id not in selected_case_ids:
            continue
        trace = dict(trace)
        trace.setdefault("_original_index", original_index)
        context_index = len(contexts)
        key = "{}|{}".format(trace.get("case_id"), trace.get("stage"))
        case = case_index.get(key) or {}
        verified_rows = verified_by_case.get(key, [])
        hard = _verified_hard_check_case(
            case=case,
            verified_rows=verified_rows,
            trace=trace,
            max_beliefs_per_case=max_beliefs_per_case,
        )
        evidence_lookup = hard.pop("evidence_lookup")
        belief_items = []
        for belief_idx, belief in enumerate(_trace_beliefs(trace)):
            rule_row = _rule_belief_row(belief, evidence_lookup)
            task_id = None
            if not hard["hard_fail"]:
                evidence_items = [
                    {"evidence_id": eid, "sentence_text": evidence_lookup[eid]}
                    for eid in rule_row["evidence_ids"]
                    if eid in evidence_lookup
                ]
                prompt = build_agent_belief_semantic_judge_prompt(
                    case_id=str(trace.get("case_id") or ""),
                    stage=str(trace.get("stage") or ""),
                    belief_text=str(belief.get("text") or ""),
                    evidence_items=evidence_items,
                    gold_goals=[str(goal) for goal in (case.get("gold_goals") or [])],
                )
                task_id = "agent_belief|{}|{}".format(context_index, belief_idx)
                tasks.append(
                    PoolTask(
                        task_id=task_id,
                        payload={
                            "kind": "belief",
                            "prompt": prompt,
                            "schema_name": "agent_belief_semantic_judge",
                            "rule_row": rule_row,
                        },
                    )
                )
            belief_items.append({"rule_row": rule_row, "task_id": task_id})

        intention_fallback = _agent_intention_rule_result(trace)
        intention_task_id = None
        if not hard["hard_fail"]:
            prompt = build_agent_intention_case_judge_prompt(
                case_id=str(trace.get("case_id") or ""),
                stage=str(trace.get("stage") or ""),
                gold_goals=[str(goal) for goal in (case.get("gold_goals") or [])],
                intentions=_trace_intentions(trace),
            )
            intention_task_id = "agent_intention|{}".format(context_index)
            tasks.append(
                PoolTask(
                    task_id=intention_task_id,
                    payload={
                        "kind": "intention",
                        "prompt": prompt,
                        "schema_name": "agent_intention_case_judge",
                        "fallback": intention_fallback,
                    },
                )
            )
        contexts.append(
            {
                "trace": trace,
                "case": case,
                "hard": hard,
                "belief_items": belief_items,
                "intention_fallback": intention_fallback,
                "intention_task_id": intention_task_id,
            }
        )

    pool_summary = None
    if tasks:
        def worker(task: PoolTask, model_cfg: LLMConfig, key_tag: str, attempt: int):
            obj, meta = generate_json(
                prompt=task.payload["prompt"],
                schema_name=task.payload["schema_name"],
                model_cfg=model_cfg,
                system_prompt=GT_SEMANTIC_JUDGE_SYSTEM_PROMPT,
                max_retries_override=0,
            )
            if obj is None:
                return None, meta
            if task.payload["kind"] == "belief":
                return _agent_belief_row_from_payload(task.payload["rule_row"], obj), meta
            return _agent_intention_result_from_payload(task.payload["fallback"], obj), meta

        pool_summary = run_task_pool(
            tasks=tasks,
            checkpoint_path=checkpoint_path,
            key_tags=tags,
            config_list_path=config_list_path,
            worker_func=worker,
            temperature=judge_temperature,
            max_output_tokens=1800,
            request_interval_sec=request_interval_sec,
            task_max_attempts=task_max_attempts,
            retry_cooldown_initial=retry_cooldown_initial,
            retry_cooldown_max=retry_cooldown_max,
            progress_interval=progress_interval,
            emit_progress=emit_progress,
            log_path=log_path,
        )

    final_results = pool_summary.final_results if pool_summary is not None else {}
    case_rows: List[Dict[str, Any]] = []
    for context in contexts:
        trace = context["trace"]
        hard = context["hard"]
        belief_rows = []
        judge_calls = 0
        judge_fallback_count = 0
        judge_error_counts: Dict[str, int] = defaultdict(int)
        for item in context["belief_items"]:
            task_id = item["task_id"]
            if task_id is None:
                belief_row = item["rule_row"]
            else:
                record = final_results.get(task_id) or {}
                if record.get("status") == "completed":
                    belief_row = record.get("result") or item["rule_row"]
                else:
                    belief_row = _agent_belief_fallback_row(item["rule_row"], str(record.get("error_type") or "judge_failed"))
            meta = belief_row.pop("_judge_meta", {"calls": 0, "fallbacks": 0, "errors": []})
            judge_calls += int(meta.get("calls") or 0)
            judge_fallback_count += int(meta.get("fallbacks") or 0)
            for error in meta.get("errors") or []:
                judge_error_counts[str(error)] += 1
            belief_rows.append(belief_row)

        intention_task_id = context["intention_task_id"]
        if intention_task_id is None:
            intention_eval = context["intention_fallback"]
        else:
            record = final_results.get(intention_task_id) or {}
            if record.get("status") == "completed":
                intention_eval = record.get("result") or context["intention_fallback"]
            else:
                intention_eval = _agent_intention_fallback_result(
                    context["intention_fallback"],
                    str(record.get("error_type") or "judge_failed"),
                )
        intention_meta = intention_eval.pop("_judge_meta", {"calls": 0, "fallbacks": 0, "errors": []})
        judge_calls += int(intention_meta.get("calls") or 0)
        judge_fallback_count += int(intention_meta.get("fallbacks") or 0)
        for error in intention_meta.get("errors") or []:
            judge_error_counts[str(error)] += 1

        belief_score = round(mean([row["belief_score"] for row in belief_rows]), 6) if belief_rows else 0.0
        goal_alignment_score = _goal_alignment_score(_trace_desires(trace), context["case"].get("gold_goals") or [])
        intention_score = float(intention_eval["score"])
        proxy_score = round(0.7 * belief_score + 0.15 * goal_alignment_score + 0.15 * intention_score, 6)
        if hard["hard_fail"] and hard_fail_policy == "zero_score":
            proxy_score = 0.0
        case_rows.append(
            {
                "case_id": trace.get("case_id"),
                "stage": trace.get("stage"),
                "_original_index": trace.get("_original_index"),
                "belief_score": belief_score,
                "goal_alignment_score": goal_alignment_score,
                "intention_reasonableness_score": intention_score,
                "proxy_score": proxy_score,
                "belief_evaluations": belief_rows,
                "intention_judge": intention_eval["judge"],
                "hard_fail": hard["hard_fail"],
                "hard_fail_reasons": hard["hard_fail_reasons"],
                "judge_calls": judge_calls,
                "judge_fallback_count": judge_fallback_count,
                "judge_error_counts": dict(sorted(judge_error_counts.items())),
            }
        )

    summary = _summarize_case_rows(case_rows=case_rows, judge_model_tag=",".join(tags))
    summary.update(
        {
            "mode": "pool",
            "worker_count": len(tags),
            "pool_completed": pool_summary.completed if pool_summary is not None else 0,
            "pool_failed": pool_summary.failed if pool_summary is not None else 0,
            "pool_cooldown_retries": pool_summary.cooldown_retries if pool_summary is not None else 0,
            "pool_resumed_final_tasks": pool_summary.resumed_final_tasks if pool_summary is not None else 0,
            "checkpoint_path": checkpoint_path,
        }
    )
    if case_output_path:
        write_jsonl(case_output_path, case_rows)
    if summary_output_path:
        write_json(summary_output_path, summary)
    return summary


def summarize_agent_semantics(
    case_output_path: str,
    summary_output_path: Optional[str] = None,
    judge_model_tag: Optional[str] = None,
) -> Dict[str, Any]:
    case_rows = list(iter_jsonl(case_output_path))
    summary = _summarize_case_rows(case_rows=case_rows, judge_model_tag=judge_model_tag)
    if summary_output_path:
        write_json(summary_output_path, summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate semantic quality of agent BDI traces.")
    parser.add_argument("--bdi_cases", required=True)
    parser.add_argument("--verified", required=True)
    parser.add_argument("--agent_traces", required=True)
    parser.add_argument("--case_output", required=True)
    parser.add_argument("--summary_output", required=True)
    parser.add_argument("--judge_mode", choices=["rule_only", "hybrid"], default="rule_only")
    parser.add_argument("--config_list_path", default=None)
    parser.add_argument("--judge_model_tag", default=None)
    parser.add_argument("--judge_request_interval", type=float, default=0.0)
    parser.add_argument("--judge_max_retries", type=int, default=3)
    parser.add_argument("--judge_temperature", type=float, default=0.0)
    parser.add_argument("--hard_fail_policy", default="zero_score")
    parser.add_argument("--max_beliefs_per_case", type=int, default=GT_COMPARISON_DEFAULTS["gt_max_beliefs"])
    parser.add_argument("--case_ids_file", default=None)
    parser.add_argument("--batch_start", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=0)
    parser.add_argument("--pool_mode", action="store_true")
    parser.add_argument("--key_tag", action="append", default=[])
    parser.add_argument("--key_file_path", default=None)
    parser.add_argument("--checkpoint_path", default=None)
    parser.add_argument("--pool_task_max_attempts", type=int, default=5)
    parser.add_argument("--pool_retry_cooldown_initial", type=float, default=10.0)
    parser.add_argument("--pool_retry_cooldown_max", type=float, default=60.0)
    parser.add_argument("--pool_request_interval", type=float, default=0.5)
    parser.add_argument("--pool_progress_interval", type=float, default=10.0)
    parser.add_argument("--pool_log_path", default=None)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.pool_mode and args.judge_mode == "hybrid":
        summary = evaluate_agent_semantics_pooled(
            bdi_cases_path=args.bdi_cases,
            verified_path=args.verified,
            agent_traces_path=args.agent_traces,
            case_output_path=args.case_output,
            summary_output_path=args.summary_output,
            config_list_path=args.config_list_path,
            key_tags=args.key_tag,
            key_file_path=args.key_file_path,
            checkpoint_path=args.checkpoint_path,
            judge_temperature=args.judge_temperature,
            hard_fail_policy=args.hard_fail_policy,
            max_beliefs_per_case=args.max_beliefs_per_case,
            case_ids_file=args.case_ids_file,
            task_max_attempts=args.pool_task_max_attempts,
            retry_cooldown_initial=args.pool_retry_cooldown_initial,
            retry_cooldown_max=args.pool_retry_cooldown_max,
            request_interval_sec=args.pool_request_interval,
            progress_interval=args.pool_progress_interval,
            log_path=args.pool_log_path,
        )
    else:
        summary = evaluate_agent_semantics(
            bdi_cases_path=args.bdi_cases,
            verified_path=args.verified,
            agent_traces_path=args.agent_traces,
            case_output_path=args.case_output,
            summary_output_path=args.summary_output,
            judge_mode=args.judge_mode,
            config_list_path=args.config_list_path,
            judge_model_tag=args.judge_model_tag,
            judge_request_interval_sec=args.judge_request_interval,
            judge_max_retries=args.judge_max_retries,
            judge_temperature=args.judge_temperature,
            hard_fail_policy=args.hard_fail_policy,
            max_beliefs_per_case=args.max_beliefs_per_case,
            case_ids_file=args.case_ids_file,
            batch_start=args.batch_start,
            batch_size=args.batch_size,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
