"""Fast GT quality proxy evaluator for inner-loop tuning."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from .constants import ALLOWED_TRANSITIONS, GT_COMPARISON_DEFAULTS, INTENTION_LABELS
from .io_utils import iter_jsonl, write_json, write_jsonl
from .llm_client import LLMConfig, generate_json, load_llm_config_by_tag
from .prompt_templates import (
    GT_SEMANTIC_JUDGE_SYSTEM_PROMPT,
    build_gt_belief_semantic_judge_prompt,
    build_gt_intention_case_judge_prompt,
)


GOAL_CANONICAL_TEXT = {
    "produce_most_likely_diagnosis": "most likely diagnosis diagnosis identify diagnosis",
    "produce_differential_diagnoses": "differential diagnoses differential diagnosis alternatives",
    "propose_recommended_tests": "recommended tests recommend tests confirmatory tests evaluation",
}

STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "for",
    "with",
    "is",
    "are",
    "be",
    "this",
    "that",
    "patient",
    "has",
    "have",
}

META_KEYWORDS = {
    "consensus",
    "agree",
    "agreement",
    "disagree",
    "discussion",
    "discuss",
    "team",
    "workflow",
    "process",
    "finalize",
    "finalization",
    "manager",
    "supervisor",
}


def _tokenize(text: str) -> List[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", (text or "").lower())
        if token not in STOPWORDS
    ]


def _belief_support_score(text: str, evidence_sentences: Sequence[str]) -> float:
    belief_tokens = _tokenize(text)
    if not belief_tokens or not evidence_sentences:
        return 0.0
    scores = []
    for sentence in evidence_sentences:
        evidence_tokens = _tokenize(sentence)
        if not evidence_tokens:
            continue
        overlap = len(set(belief_tokens) & set(evidence_tokens)) / max(len(set(belief_tokens)), 1)
        scores.append(overlap)
    return max(scores) if scores else 0.0


def _is_atomic(text: str) -> int:
    lowered = (text or "").lower()
    separators = lowered.count(";") + lowered.count(" and ") + lowered.count(" but ") + lowered.count(",")
    return 1 if separators <= 1 else 0


def _is_meta_belief(text: str) -> int:
    lowered = (text or "").lower()
    return 1 if any(keyword in lowered for keyword in META_KEYWORDS) else 0


def _requires_external_knowledge(text: str, support_score: float) -> int:
    lowered = (text or "").lower()
    if support_score >= 0.5:
        return 0
    inference_markers = ["suggests", "consistent with", "typical", "classic for", "indicates"]
    return 1 if any(marker in lowered for marker in inference_markers) else 0


def _is_clinically_significant(text: str, support_score: float) -> int:
    tokens = _tokenize(text)
    if len(tokens) < 2:
        return 0
    if _is_meta_belief(text):
        return 0
    return 1 if support_score >= 0.5 else 0


def _belief_score_from_flags(
    support: int,
    atomic: int,
    meta: int,
    external: int,
    significant: int,
) -> float:
    return round(
        0.4 * support
        + 0.2 * atomic
        + 0.15 * (1 - meta)
        + 0.15 * (1 - external)
        + 0.1 * significant,
        6,
    )


def _rule_belief_row(belief: Dict[str, Any], evidence_lookup: Dict[str, str]) -> Dict[str, Any]:
    evidence_ids = [str(value) for value in (belief.get("evidence_ids") or []) if str(value).strip()]
    evidence_sentences = [evidence_lookup[eid] for eid in evidence_ids if eid in evidence_lookup]
    support_score = _belief_support_score(str(belief.get("text") or ""), evidence_sentences)
    support = 1 if support_score >= 0.5 else 0
    atomic = _is_atomic(str(belief.get("text") or ""))
    meta = _is_meta_belief(str(belief.get("text") or ""))
    external = _requires_external_knowledge(str(belief.get("text") or ""), support_score)
    significant = _is_clinically_significant(str(belief.get("text") or ""), support_score)
    return {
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
        "judge_reason": "rule_heuristic",
        "judge_fallback": None,
    }


def _goal_alignment_score(desires: Sequence[Dict[str, Any]], gold_goals: Sequence[str]) -> float:
    if not gold_goals:
        return 1.0
    desire_texts = [" ".join(_tokenize(str(desire.get("text") or ""))) for desire in desires]
    if not desire_texts:
        return 0.0
    scores = []
    for goal in gold_goals:
        best = 0.0
        for desire_text in desire_texts:
            desire_tokens = set(_tokenize(desire_text))
            if goal == "produce_most_likely_diagnosis":
                best = max(
                    best,
                    1.0
                    if {"diagnosis"} & desire_tokens and ({"likely", "identify", "most"} & desire_tokens)
                    else 0.0,
                )
                continue
            if goal == "produce_differential_diagnoses":
                best = max(
                    best,
                    1.0 if {"differential", "alternatives", "diagnoses"} & desire_tokens else 0.0,
                )
                continue
            if goal == "propose_recommended_tests":
                best = max(
                    best,
                    1.0
                    if ({"test", "tests", "confirmatory"} & desire_tokens)
                    and ({"recommend", "recommended", "evaluation"} & desire_tokens)
                    else 0.0,
                )
                continue
            goal_text = GOAL_CANONICAL_TEXT.get(str(goal), str(goal).replace("_", " "))
            goal_tokens = set(_tokenize(goal_text))
            if goal_tokens:
                best = max(best, len(goal_tokens & desire_tokens) / len(goal_tokens))
        scores.append(best)
    return round(mean(scores), 6) if scores else 0.0


def _intention_ratios(intentions: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    if not intentions:
        return {"valid_ratio": 1.0, "transition_ratio": 1.0}
    labels = [str(item.get("intention_label") or "") for item in intentions]
    valid_ratio = sum(1 for label in labels if label in INTENTION_LABELS) / len(labels)
    if len(labels) == 1:
        transition_ratio = 1.0 if labels[0] in INTENTION_LABELS else 0.0
    else:
        transitions = list(zip(labels, labels[1:]))
        transition_ratio = (
            sum(
                1
                for pair in transitions
                if pair in ALLOWED_TRANSITIONS
                or (pair[1] == "finalization" and pair[0] in INTENTION_LABELS)
            )
            / len(transitions)
            if transitions
            else 1.0
        )
    return {
        "valid_ratio": round(valid_ratio, 6),
        "transition_ratio": round(transition_ratio, 6),
    }


def _intention_coherence(intentions: Sequence[Dict[str, Any]]) -> float:
    ratios = _intention_ratios(intentions)
    return round((ratios["valid_ratio"] + ratios["transition_ratio"]) / 2, 6)


def _required_belief_fields_present(belief: Dict[str, Any]) -> bool:
    text = str(belief.get("text") or "").strip()
    evidence_ids = belief.get("evidence_ids") or []
    return bool(text) and isinstance(evidence_ids, list) and len(evidence_ids) >= 1


def _hard_check_case(case: Dict[str, Any], gt_row: Dict[str, Any], max_beliefs: int) -> Dict[str, Any]:
    evidence_lookup = {
        str(ev.get("evidence_id")): str(ev.get("sentence_text") or "")
        for ev in (case.get("evidence_bank") or [])
        if str(ev.get("evidence_id") or "").strip()
    }
    beliefs = gt_row.get("gt_beliefs") or []
    intentions = gt_row.get("gt_intentions") or []
    reasons: List[str] = []

    if not isinstance(beliefs, list):
        reasons.append("invalid_belief_list")
        beliefs = []
    if len(beliefs) > max_beliefs:
        reasons.append("belief_count_exceeds_limit")
    for belief in beliefs:
        if not _required_belief_fields_present(belief):
            reasons.append("missing_belief_fields")
            continue
        evidence_ids = [str(value) for value in (belief.get("evidence_ids") or []) if str(value).strip()]
        if len(evidence_ids) < 1 or len(evidence_ids) > 2:
            reasons.append("invalid_evidence_id_count")
        if any(eid not in evidence_lookup for eid in evidence_ids):
            reasons.append("invalid_evidence_id")
    for intention in intentions:
        if str(intention.get("intention_label") or "") not in INTENTION_LABELS:
            reasons.append("invalid_intention_label")
    unique_reasons = sorted(set(reasons))
    return {
        "hard_fail": bool(unique_reasons),
        "hard_fail_reasons": unique_reasons,
        "evidence_lookup": evidence_lookup,
    }


def _as_binary_flag(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return 1 if float(value) >= 1 else 0 if float(value) <= 0 else None
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes"}:
            return 1
        if lowered in {"0", "false", "no"}:
            return 0
    return None


def _as_unit_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except Exception:
        return None
    if number < 0.0 or number > 1.0:
        return None
    return round(number, 6)


def _selected_case_ids(case_ids_file: Optional[str], batch_start: int, batch_size: int) -> Optional[Set[str]]:
    if not case_ids_file:
        return None
    with open(case_ids_file, "r", encoding="utf-8") as f:
        case_ids = [line.strip() for line in f if line.strip()]
    start = max(batch_start, 0)
    if batch_size > 0:
        case_ids = case_ids[start : start + batch_size]
    else:
        case_ids = case_ids[start:]
    return set(case_ids)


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


def _belief_evidence_items(belief: Dict[str, Any], evidence_lookup: Dict[str, str]) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    for evidence_id in belief.get("evidence_ids") or []:
        eid = str(evidence_id).strip()
        if not eid or eid not in evidence_lookup:
            continue
        items.append({"evidence_id": eid, "sentence_text": evidence_lookup[eid]})
    return items


def _judge_belief_row(
    belief: Dict[str, Any],
    case: Dict[str, Any],
    gt_row: Dict[str, Any],
    evidence_lookup: Dict[str, str],
    judge_cfg: Optional[LLMConfig],
    judge_max_retries: int,
) -> Dict[str, Any]:
    rule_row = _rule_belief_row(belief, evidence_lookup)
    if judge_cfg is None:
        return rule_row

    prompt = build_gt_belief_semantic_judge_prompt(
        case_id=str(gt_row.get("case_id") or ""),
        stage=str(gt_row.get("stage") or ""),
        belief_text=str(belief.get("text") or ""),
        evidence_items=_belief_evidence_items(belief, evidence_lookup),
        gold_goals=[str(goal) for goal in (case.get("gold_goals") or [])],
    )
    obj, meta = generate_json(
        prompt=prompt,
        schema_name="gt_belief_semantic_judge",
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
    gt_row: Dict[str, Any],
    judge_cfg: Optional[LLMConfig],
    judge_max_retries: int,
) -> Dict[str, Any]:
    intentions = gt_row.get("gt_intentions") or []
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

    prompt = build_gt_intention_case_judge_prompt(
        case_id=str(gt_row.get("case_id") or ""),
        stage=str(gt_row.get("stage") or ""),
        gold_goals=[str(goal) for goal in (case.get("gold_goals") or [])],
        intentions=[dict(item) for item in intentions],
    )
    obj, meta = generate_json(
        prompt=prompt,
        schema_name="gt_intention_case_judge",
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


def _summarize_case_rows(case_rows: Sequence[Dict[str, Any]], hard_fail_policy: str, judge_model_tag: Optional[str]) -> Dict[str, Any]:
    all_belief_rows = [
        belief_row
        for case_row in case_rows
        for belief_row in (case_row.get("belief_evaluations") or [])
    ]
    judge_error_counts: Dict[str, int] = defaultdict(int)
    judge_calls = 0
    judge_fallback_count = 0
    for case_row in case_rows:
        judge_calls += int(case_row.get("judge_calls") or 0)
        judge_fallback_count += int(case_row.get("judge_fallback_count") or 0)
        for key, value in (case_row.get("judge_error_counts") or {}).items():
            judge_error_counts[str(key)] += int(value)

    return {
        "cases": len(case_rows),
        "hard_failed_cases": sum(1 for row in case_rows if row.get("hard_fail")),
        "mean_proxy_score": round(mean([row["proxy_score"] for row in case_rows]), 6) if case_rows else 0.0,
        "mean_belief_score": round(mean([row["belief_score"] for row in case_rows]), 6) if case_rows else 0.0,
        "mean_goal_alignment_score": round(mean([row["goal_alignment_score"] for row in case_rows]), 6) if case_rows else 0.0,
        "mean_intention_coherence_score": round(
            mean([row["intention_coherence_score"] for row in case_rows]), 6
        )
        if case_rows
        else 0.0,
        "mean_support_rate": round(mean([row["supported_by_evidence"] for row in all_belief_rows]), 6)
        if all_belief_rows
        else 0.0,
        "mean_atomic_rate": round(mean([row["atomic"] for row in all_belief_rows]), 6)
        if all_belief_rows
        else 0.0,
        "mean_meta_rate": round(mean([row["meta_belief"] for row in all_belief_rows]), 6)
        if all_belief_rows
        else 0.0,
        "mean_external_knowledge_rate": round(
            mean([row["requires_external_knowledge"] for row in all_belief_rows]), 6
        )
        if all_belief_rows
        else 0.0,
        "mean_clinically_significant_rate": round(
            mean([row["clinically_significant"] for row in all_belief_rows]), 6
        )
        if all_belief_rows
        else 0.0,
        "mean_intention_reasonableness_score": round(
            mean([row["intention_coherence_score"] for row in case_rows]), 6
        )
        if case_rows
        else 0.0,
        "judge_calls": judge_calls,
        "judge_fallback_count": judge_fallback_count,
        "judge_error_counts": dict(sorted(judge_error_counts.items())),
        "judge_model_tag": judge_model_tag,
        "hard_fail_policy": hard_fail_policy,
    }


def evaluate_gt_quality(
    bdi_cases_path: str,
    gt_bdi_path: str,
    hard_checks_output_path: Optional[str] = None,
    case_output_path: Optional[str] = None,
    summary_output_path: Optional[str] = None,
    hard_fail_policy: str = "zero_score",
    judge_mode: str = "rule_only",
    config_list_path: Optional[str] = None,
    judge_model_tag: Optional[str] = None,
    judge_request_interval_sec: float = 0.0,
    judge_max_retries: int = 3,
    judge_temperature: float = 0.0,
    max_beliefs: int = GT_COMPARISON_DEFAULTS["gt_max_beliefs"],
    case_ids_file: Optional[str] = None,
    batch_start: int = 0,
    batch_size: int = 0,
) -> Dict[str, Any]:
    if judge_mode not in {"rule_only", "hybrid"}:
        raise ValueError("Unsupported judge_mode: {}".format(judge_mode))

    cases = {"{}|{}".format(row.get("case_id"), row.get("stage")): row for row in iter_jsonl(bdi_cases_path)}
    selected_case_ids = _selected_case_ids(case_ids_file, batch_start=batch_start, batch_size=batch_size)
    judge_cfg = _load_judge_cfg(
        judge_mode=judge_mode,
        config_list_path=config_list_path,
        judge_model_tag=judge_model_tag,
        judge_request_interval_sec=judge_request_interval_sec,
        judge_max_retries=judge_max_retries,
        judge_temperature=judge_temperature,
    )

    hard_rows: List[Dict[str, Any]] = []
    case_rows: List[Dict[str, Any]] = []

    for gt_row in iter_jsonl(gt_bdi_path):
        case_id = str(gt_row.get("case_id") or "")
        if selected_case_ids is not None and case_id not in selected_case_ids:
            continue
        key = "{}|{}".format(gt_row.get("case_id"), gt_row.get("stage"))
        case = cases.get(key) or {}
        hard = _hard_check_case(case, gt_row, max_beliefs=max_beliefs)
        evidence_lookup = hard.pop("evidence_lookup")
        case_judge_calls = 0
        case_judge_fallbacks = 0
        case_judge_errors: Dict[str, int] = defaultdict(int)

        effective_judge_cfg = None if hard["hard_fail"] else judge_cfg
        belief_rows = []
        for belief in (gt_row.get("gt_beliefs") or []):
            belief_row = _judge_belief_row(
                belief=belief,
                case=case,
                gt_row=gt_row,
                evidence_lookup=evidence_lookup,
                judge_cfg=effective_judge_cfg,
                judge_max_retries=judge_max_retries,
            )
            judge_meta = belief_row.pop("_judge_meta", {"calls": 0, "fallbacks": 0, "errors": []})
            case_judge_calls += int(judge_meta.get("calls") or 0)
            case_judge_fallbacks += int(judge_meta.get("fallbacks") or 0)
            for error in judge_meta.get("errors") or []:
                case_judge_errors[str(error)] += 1
            belief_rows.append(belief_row)

        belief_score = round(mean([row["belief_score"] for row in belief_rows]), 6) if belief_rows else 0.0
        goal_score = _goal_alignment_score(gt_row.get("gt_desires") or [], case.get("gold_goals") or [])
        intention_eval = _judge_intentions(
            case=case,
            gt_row=gt_row,
            judge_cfg=effective_judge_cfg,
            judge_max_retries=judge_max_retries,
        )
        intention_meta = intention_eval.pop("_judge_meta", {"calls": 0, "fallbacks": 0, "errors": []})
        case_judge_calls += int(intention_meta.get("calls") or 0)
        case_judge_fallbacks += int(intention_meta.get("fallbacks") or 0)
        for error in intention_meta.get("errors") or []:
            case_judge_errors[str(error)] += 1

        intention_score = float(intention_eval["score"])
        proxy_score = round(0.7 * belief_score + 0.15 * goal_score + 0.15 * intention_score, 6)
        if hard["hard_fail"] and hard_fail_policy == "zero_score":
            proxy_score = 0.0

        hard_row = {
            "case_id": gt_row.get("case_id"),
            "stage": gt_row.get("stage"),
            "hard_fail": hard["hard_fail"],
            "hard_fail_reasons": hard["hard_fail_reasons"],
        }
        case_row = {
            "case_id": gt_row.get("case_id"),
            "stage": gt_row.get("stage"),
            "belief_score": belief_score,
            "goal_alignment_score": goal_score,
            "intention_coherence_score": intention_score,
            "proxy_score": proxy_score,
            "belief_evaluations": belief_rows,
            "intention_judge": intention_eval["judge"],
            "hard_fail": hard["hard_fail"],
            "hard_fail_reasons": hard["hard_fail_reasons"],
            "judge_calls": case_judge_calls,
            "judge_fallback_count": case_judge_fallbacks,
            "judge_error_counts": dict(sorted(case_judge_errors.items())),
        }
        hard_rows.append(hard_row)
        case_rows.append(case_row)

    summary = _summarize_case_rows(
        case_rows=case_rows,
        hard_fail_policy=hard_fail_policy,
        judge_model_tag=judge_model_tag if judge_mode == "hybrid" else None,
    )
    if hard_checks_output_path:
        write_jsonl(hard_checks_output_path, hard_rows)
    if case_output_path:
        write_jsonl(case_output_path, case_rows)
    if summary_output_path:
        write_json(summary_output_path, summary)
    return summary


def summarize_quality_outputs(
    case_output_path: str,
    summary_output_path: Optional[str] = None,
    hard_fail_policy: str = "zero_score",
    judge_model_tag: Optional[str] = None,
) -> Dict[str, Any]:
    case_rows = list(iter_jsonl(case_output_path))
    summary = _summarize_case_rows(
        case_rows=case_rows,
        hard_fail_policy=hard_fail_policy,
        judge_model_tag=judge_model_tag,
    )
    if summary_output_path:
        write_json(summary_output_path, summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate GT quality proxy metrics.")
    parser.add_argument("--bdi_cases", required=True)
    parser.add_argument("--gt_bdi", required=True)
    parser.add_argument("--hard_checks_output", required=True)
    parser.add_argument("--case_output", required=True)
    parser.add_argument("--summary_output", required=True)
    parser.add_argument("--hard_fail_policy", default="zero_score")
    parser.add_argument("--judge_mode", choices=["rule_only", "hybrid"], default="rule_only")
    parser.add_argument("--config_list_path", default=None)
    parser.add_argument("--judge_model_tag", default=None)
    parser.add_argument("--judge_request_interval", type=float, default=0.0)
    parser.add_argument("--judge_max_retries", type=int, default=3)
    parser.add_argument("--judge_temperature", type=float, default=0.0)
    parser.add_argument("--max_beliefs", type=int, default=GT_COMPARISON_DEFAULTS["gt_max_beliefs"])
    parser.add_argument("--case_ids_file", default=None)
    parser.add_argument("--batch_start", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=0)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    summary = evaluate_gt_quality(
        bdi_cases_path=args.bdi_cases,
        gt_bdi_path=args.gt_bdi,
        hard_checks_output_path=args.hard_checks_output,
        case_output_path=args.case_output,
        summary_output_path=args.summary_output,
        hard_fail_policy=args.hard_fail_policy,
        judge_mode=args.judge_mode,
        config_list_path=args.config_list_path,
        judge_model_tag=args.judge_model_tag,
        judge_request_interval_sec=args.judge_request_interval,
        judge_max_retries=args.judge_max_retries,
        judge_temperature=args.judge_temperature,
        max_beliefs=args.max_beliefs,
        case_ids_file=args.case_ids_file,
        batch_start=args.batch_start,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
