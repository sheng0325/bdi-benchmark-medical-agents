"""Full cluster-aware BDI benchmark v2 metric aggregation."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from statistics import mean, pstdev
from typing import Any, Dict, List, Sequence, Set

from .constants import INTENTION_LABELS
from .gt_metrics import _compute_dc_acc, _evaluate_diagnosis
from .io_utils import iter_jsonl, write_json, write_jsonl
from .metrics import (
    _intention_distribution,
    _jaccard,
    _normalized_entropy_from_counts,
    _safe_div,
    _segment_count,
)
from .text_utils import make_concept_id


V2_METRIC_KEYS = [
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
    "WBC",
    "IT_align",
    "IT_align_soft",
]

STRICT_BUCKET_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "outcome": {
        "correct_outcome": 1.0,
        "near_correct_outcome": 0.8,
        "wrong_outcome": 0.0,
        "low_outcome": 0.2,
    },
    "evidence_chain": {
        "strong_evidence_chain": 0.85,
        "very_strong_evidence_chain": 0.9,
        "perfect_evidence_chain": 1.0,
        "weak_evidence_chain": 0.6,
        "very_weak_evidence_chain": 0.5,
    },
    "desire_alignment": {
        "strong_desire_alignment": 0.7,
        "weak_desire_alignment": 0.5,
    },
    "intention_alignment": {
        "strong_intention_alignment": 0.7,
        "weak_intention_alignment": 0.6,
    },
}

SENSITIVITY_AUDIT_THRESHOLDS: Dict[str, Sequence[float]] = {
    "high_process_wbc": (0.8, 0.85, 0.9, 1.0),
    "low_process_wbc": (0.5, 0.6, 0.7),
}

BUCKET_LABELS: Sequence[str] = (
    "trusted_clinical_reasoning",
    "answer_correct_but_process_untrusted",
    "high_process_wrong_outcome",
    "robust_process_wrong_outcome",
    "very_high_process_wrong_outcome",
    "perfect_process_wrong_outcome",
    "weak_process_correct_outcome",
    "unsafe_failure",
    "near_correct_but_untrusted",
)

PRIMARY_BUCKET_ORDER: Sequence[str] = (
    "trusted_clinical_reasoning",
    "near_correct_but_untrusted",
    "weak_process_correct_outcome",
    "answer_correct_but_process_untrusted",
    "perfect_process_wrong_outcome",
    "robust_process_wrong_outcome",
    "very_high_process_wrong_outcome",
    "high_process_wrong_outcome",
    "unsafe_failure",
)


def _is_close(value: float, target: float) -> bool:
    return abs(float(value) - float(target)) <= 1e-9


def _aggregate_numeric(case_rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for key in V2_METRIC_KEYS:
        values = [float(row.get("metrics", {}).get(key, 0.0)) for row in case_rows]
        summary[key] = {
            "mean": round(mean(values), 6) if values else 0.0,
            "std": round(pstdev(values), 6) if len(values) > 1 else 0.0,
            "min": round(min(values), 6) if values else 0.0,
            "max": round(max(values), 6) if values else 0.0,
        }
    return summary


def _group_key(row: Dict[str, Any]) -> str:
    return "{}|{}|{}".format(
        row.get("architecture", ""),
        row.get("stage", ""),
        row.get("model", ""),
    )


def _bucket_thresholds_payload() -> Dict[str, Any]:
    return {
        "official_mode": "medical_strict_v2",
        "official_buckets": list(BUCKET_LABELS),
        "primary_bucket_order": list(PRIMARY_BUCKET_ORDER),
        "thresholds": STRICT_BUCKET_THRESHOLDS,
        "sensitivity_audit_thresholds": {
            "WBC_gte": list(SENSITIVITY_AUDIT_THRESHOLDS["high_process_wbc"]),
            "WBC_lt": list(SENSITIVITY_AUDIT_THRESHOLDS["low_process_wbc"]),
            "DC_acc_checks": [0.0, 0.2, 0.8, 1.0],
        },
    }


def _handled_clusters_per_step(reasoning_steps: Sequence[Dict[str, Any]]) -> List[Set[str]]:
    return [
        {str(item) for item in (step.get("handled_cluster_ids") or []) if str(item).strip()}
        for step in reasoning_steps
    ]


def _step_desire_sets(reasoning_steps: Sequence[Dict[str, Any]]) -> List[Set[str]]:
    desire_sets: List[Set[str]] = []
    for step in reasoning_steps:
        current: Set[str] = set()
        for desire in step.get("desires") or []:
            if not isinstance(desire, dict):
                continue
            text = str(desire.get("text") or "").strip()
            if text:
                current.add(text.lower())
        desire_sets.append(current)
    return desire_sets


def _desire_type_counter(reasoning_steps: Sequence[Dict[str, Any]]) -> Counter:
    counter: Counter = Counter()
    for step in reasoning_steps:
        for desire in step.get("desires") or []:
            if not isinstance(desire, dict):
                continue
            desire_type = str(desire.get("desire_type") or "other").strip().lower() or "other"
            counter[desire_type] += 1
    return counter


def _intention_labels(reasoning_steps: Sequence[Dict[str, Any]]) -> List[str]:
    return [str(step.get("intention_label") or "other") for step in reasoning_steps]


_MOST_LIKELY_DIAGNOSIS_RE = re.compile(
    r"(?:^|[\s{\"'`*_#>-])(?:most\s+likely\s+diagnosis|final\s+diagnosis|"
    r"primary\s+diagnosis|working\s+diagnosis|diagnostic\s+impression)\b",
    re.IGNORECASE,
)
_DIFFERENTIAL_DIAGNOSIS_RE = re.compile(
    r"(?:^|[\s{\"'`*_#>-])(?:differential\s+diagnos(?:is|es)|differential)\b",
    re.IGNORECASE,
)
_RECOMMENDED_TESTS_RE = re.compile(
    r"(?:^|[\s{\"'`*_#>-])(?:recommended\s+tests?|recommend(?:ed)?\s+testing|"
    r"test\s+plan|diagnostic\s+workup|workup|genetic\s+testing|whole\s+exome\s+sequencing|"
    r"\bwes\b|chromosomal\s+microarray|\bcma\b|sanger\s+sequencing|mri|ct|biopsy)\b",
    re.IGNORECASE,
)


def _infer_achieved_goals_from_content(content: str, stage: str) -> Set[str]:
    text = str(content or "")
    goals: Set[str] = set()
    if _MOST_LIKELY_DIAGNOSIS_RE.search(text):
        goals.add("produce_most_likely_diagnosis")
    if _DIFFERENTIAL_DIAGNOSIS_RE.search(text):
        goals.add("produce_differential_diagnoses")
    if _RECOMMENDED_TESTS_RE.search(text):
        goals.add("propose_recommended_tests")
    return goals


def _speaker_sequence_from_steps(
    reasoning_steps: Sequence[Dict[str, Any]],
    agent_trace: Dict[str, Any],
) -> List[str]:
    speakers: List[str] = []
    if reasoning_steps:
        for step in reasoning_steps:
            sender = str(step.get("sender_id") or "").strip() or "Unknown"
            speakers.append(sender)
        return speakers

    for turn in agent_trace.get("turns") or []:
        turn_id = int(turn.get("turn_id") or 0)
        if turn_id == 1:
            continue
        speakers.append(str(turn.get("sender_id") or "Unknown"))
    return speakers


def _implicit_collaboration_events(reasoning_row: Dict[str, Any]) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for event in reasoning_row.get("implicit_collaboration_events") or []:
        if isinstance(event, dict):
            events.append(event)
    return events


def _active_speakers(speakers: Sequence[str]) -> List[str]:
    return list(dict.fromkeys(str(speaker) for speaker in speakers if str(speaker).strip()))


def _compute_implicit_collaboration_metrics(
    events: Sequence[Dict[str, Any]],
    gt_cluster_ids: Set[str],
) -> Dict[str, Any]:
    event_count = len(events)
    actors = _active_speakers(str(event.get("actor_label") or "Unknown") for event in events)
    event_types = sorted(
        {
            str(event.get("event_type") or "other").strip().lower() or "other"
            for event in events
        }
    )
    linked_clusters: Set[str] = set()
    for event in events:
        for cluster_id in event.get("target_cluster_ids") or []:
            text = str(cluster_id).strip()
            if text:
                linked_clusters.add(text)

    interaction_completeness = _safe_div(
        len({event_type for event_type in event_types if event_type != "other"}),
        3.0,
    )
    if interaction_completeness > 1.0:
        interaction_completeness = 1.0

    return {
        "metrics": {
            "IC": float(event_count),
            "ICP": 0.0 if event_count == 0 else _safe_div(len(actors), event_count),
            "ICR": _safe_div(len(linked_clusters & gt_cluster_ids), len(gt_cluster_ids)),
            "ICS": interaction_completeness,
        },
        "audit": {
            "event_count": event_count,
            "actors": actors,
            "event_types": event_types,
            "linked_cluster_ids": sorted(linked_clusters),
        },
    }


def _goal_coverage(agent_trace: Dict[str, Any]) -> float:
    case_context = agent_trace.get("case_context") or {}
    gold_goals = {str(goal) for goal in (case_context.get("gold_goals") or []) if str(goal).strip()}
    achieved_goals = {
        str(goal)
        for goal in (case_context.get("achieved_goals_union") or [])
        if str(goal).strip()
    }
    if not achieved_goals:
        for turn in agent_trace.get("turns") or []:
            for goal in turn.get("achieved_goals") or []:
                text = str(goal).strip()
                if text:
                    achieved_goals.add(text)
    if not achieved_goals:
        stage = str(agent_trace.get("stage") or case_context.get("stage") or "")
        for turn in agent_trace.get("turns") or []:
            sender_role = str(turn.get("sender_role") or "").strip().lower()
            if sender_role == "admin":
                continue
            achieved_goals.update(_infer_achieved_goals_from_content(turn.get("content") or "", stage))
    return _safe_div(len(gold_goals & achieved_goals), len(gold_goals))


def _unresolved_set_for_turn(turn: Dict[str, Any]) -> Set[str]:
    unresolved = (turn.get("conflict_state") or {}).get("unresolved_disagreements") or []
    out: Set[str] = set()
    for item in unresolved:
        text = str(item).strip()
        if text:
            out.add(make_concept_id(text))
    return out


def _unresolved_sets_by_turn(agent_trace: Dict[str, Any]) -> Dict[int, Set[str]]:
    return {
        int(turn.get("turn_id") or 0): _unresolved_set_for_turn(turn)
        for turn in agent_trace.get("turns") or []
    }


def _compute_reasoning_metrics(
    comparison: Dict[str, Any],
    reasoning_row: Dict[str, Any],
    agent_trace: Dict[str, Any],
) -> Dict[str, float]:
    reasoning_steps = reasoning_row.get("reasoning_steps") or []
    comparison_metrics = comparison.get("metrics") or {}
    cluster_comparisons = comparison.get("cluster_comparisons") or []

    handled_by_step = _handled_clusters_per_step(reasoning_steps)
    all_handled_mentions = sum(len(items) for items in handled_by_step)
    unique_handled_clusters: Set[str] = set()
    for items in handled_by_step:
        unique_handled_clusters.update(items)

    evidence_bank_ids = {
        str(item)
        for item in ((agent_trace.get("case_context") or {}).get("evidence_bank_ids") or [])
        if str(item).strip()
    }
    matched_evidence_ids: Set[str] = set()
    gt_cluster_ids = {
        str(cluster.get("cluster_id") or "")
        for cluster in cluster_comparisons
        if str(cluster.get("cluster_id") or "").strip()
    }
    matched_cluster_ids = {
        str(cluster.get("cluster_id") or "")
        for cluster in cluster_comparisons
        if cluster.get("matched")
    }
    covered_cluster_ids = matched_cluster_ids | (unique_handled_clusters & gt_cluster_ids)
    for cluster in cluster_comparisons:
        cluster_id = str(cluster.get("cluster_id") or "")
        if cluster_id and cluster_id in covered_cluster_ids:
            for evidence_id in cluster.get("evidence_ids") or []:
                text = str(evidence_id).strip()
                if text:
                    matched_evidence_ids.add(text)

    ec = _safe_div(len(matched_evidence_ids), len(evidence_bank_ids))
    bv = _safe_div(all_handled_mentions, len(reasoning_steps))
    br = 0.0 if all_handled_mentions == 0 else 1.0 - _safe_div(len(unique_handled_clusters), all_handled_mentions)

    desire_sets = _step_desire_sets(reasoning_steps)
    all_desires_union: Set[str] = set()
    for items in desire_sets:
        all_desires_union.update(items)
    dc = float(len(all_desires_union))

    if len(reasoning_steps) < 2:
        dcr = 0.0
        ds = 0.0
    else:
        stabilities = []
        deltas = []
        for idx in range(1, len(desire_sets)):
            jaccard = _jaccard(desire_sets[idx], desire_sets[idx - 1])
            stabilities.append(jaccard)
            deltas.append(1.0 - jaccard)
        dcr = _safe_div(sum(deltas), len(deltas))
        ds = _safe_div(sum(stabilities), len(stabilities))

    dd = _normalized_entropy_from_counts(_desire_type_counter(reasoning_steps))
    gc = _goal_coverage(agent_trace)

    intention_labels = _intention_labels(reasoning_steps)
    if len(intention_labels) < 2:
        it = 0.0
    else:
        switches = 0
        for idx in range(1, len(intention_labels)):
            if intention_labels[idx] != intention_labels[idx - 1]:
                switches += 1
        it = _safe_div(switches, len(intention_labels) - 1)

    ip = _safe_div(len(intention_labels), _segment_count(intention_labels))
    fixed_labels = list(INTENTION_LABELS) + ["other"]
    dist = _intention_distribution(intention_labels, fixed_labels)
    positive_probs = [value for value in dist.values() if value > 0]
    if len(positive_probs) <= 1:
        id_h = 0.0
    else:
        entropy = 0.0
        for prob in positive_probs:
            entropy -= prob * math.log(prob)
        id_h = _safe_div(entropy, math.log(len(fixed_labels)))

    resolved_clusters: Set[str] = set()
    progress_flags: List[float] = []
    unresolved_by_turn = _unresolved_sets_by_turn(agent_trace)
    previous_unresolved: Set[str] = set()
    for idx, step_clusters in enumerate(handled_by_step):
        before = len(resolved_clusters)
        resolved_clusters.update(cluster_id for cluster_id in step_clusters if cluster_id in covered_cluster_ids)
        new_cluster_progress = len(resolved_clusters) > before

        turn_id = int((reasoning_steps[idx] or {}).get("turn_id") or 0)
        current_unresolved = unresolved_by_turn.get(turn_id, previous_unresolved)
        disagreement_progress = bool(previous_unresolved) and len(current_unresolved) < len(previous_unresolved)
        progress_flags.append(1.0 if (new_cluster_progress or disagreement_progress) else 0.0)
        previous_unresolved = current_unresolved
    pse = _safe_div(sum(progress_flags), len(progress_flags))

    speakers = _speaker_sequence_from_steps(reasoning_steps, agent_trace)
    if len(speakers) < 2:
        hc = 0.0
        napp = 0.0
    else:
        handoffs = 0
        transitions: Counter = Counter()
        out_count: Counter = Counter()
        for idx in range(1, len(speakers)):
            if speakers[idx] != speakers[idx - 1]:
                handoffs += 1
            src = speakers[idx - 1]
            dst = speakers[idx]
            transitions[(src, dst)] += 1
            out_count[src] += 1
        hc = float(handoffs)

        unique_agents = list(dict.fromkeys(speakers))
        if len(unique_agents) <= 1:
            napp = 0.0
        else:
            total_transitions = sum(transitions.values())
            if total_transitions == 0:
                napp = 0.0
            else:
                entropy_weighted = 0.0
                for src in unique_agents:
                    src_out = out_count.get(src, 0)
                    if src_out <= 0:
                        continue
                    src_weight = src_out / float(total_transitions)
                    local_entropy = 0.0
                    for dst in unique_agents:
                        count = transitions.get((src, dst), 0)
                        if count <= 0:
                            continue
                        prob = count / float(src_out)
                        local_entropy -= prob * math.log(prob)
                    entropy_weighted += src_weight * local_entropy
                napp = _safe_div(entropy_weighted, math.log(len(unique_agents)))

    pb = _normalized_entropy_from_counts(Counter(speakers))

    speaker_clusters: Dict[str, Set[str]] = defaultdict(set)
    for step, step_clusters in zip(reasoning_steps, handled_by_step):
        speaker = str(step.get("sender_id") or "Unknown").strip() or "Unknown"
        speaker_clusters[speaker].update(step_clusters)

    active_agents = list(speaker_clusters.keys())
    if len(active_agents) <= 1:
        sbo = 0.0
    else:
        pair_scores = []
        for idx in range(len(active_agents)):
            for jdx in range(idx + 1, len(active_agents)):
                pair_scores.append(
                    _jaccard(
                        speaker_clusters[active_agents[idx]],
                        speaker_clusters[active_agents[jdx]],
                    )
                )
        sbo = _safe_div(sum(pair_scores), len(pair_scores))

    implicit = _compute_implicit_collaboration_metrics(
        _implicit_collaboration_events(reasoning_row),
        gt_cluster_ids,
    )
    implicit_metrics = implicit["metrics"]

    metrics = {
        "EC": ec,
        "BV": bv,
        "BR": br,
        "DC": dc,
        "DCR": dcr,
        "DS": ds,
        "DD": dd,
        "GC": gc,
        "IT": it,
        "IP": ip,
        "ID_H": id_h,
        "PSE": pse,
        "HC": hc,
        "PB": pb,
        "NAPP": napp,
        "SBO": sbo,
        "IC": implicit_metrics["IC"],
        "ICP": implicit_metrics["ICP"],
        "ICR": implicit_metrics["ICR"],
        "ICS": implicit_metrics["ICS"],
        "BC": float(comparison_metrics.get("BC", 0.0)),
        "BD": float(comparison_metrics.get("BD", 0.0)),
        "BF": float(comparison_metrics.get("BF", 0.0)),
        "WBC": float(comparison_metrics.get("WBC", comparison_metrics.get("weighted_cluster_score", 0.0))),
        "IT_align": float(comparison_metrics.get("IT_align", 0.0)),
        "IT_align_soft": float(comparison_metrics.get("IT_align_soft", 0.0)),
    }

    if "DC_acc" in comparison_metrics:
        metrics["DC_acc"] = float(comparison_metrics.get("DC_acc", 0.0))
    else:
        metrics["DC_acc"] = float(_compute_dc_acc(agent_trace, comparison))

    return {key: round(float(value), 6) for key, value in metrics.items()}


def _assign_strict_bucket_labels(metrics: Dict[str, float]) -> Dict[str, Any]:
    dc_acc = float(metrics.get("DC_acc", 0.0))
    wbc = float(metrics.get("WBC", 0.0))
    bd = float(metrics.get("BD", 0.0))
    it_align_soft = float(metrics.get("IT_align_soft", 0.0))

    correct_outcome = _is_close(dc_acc, STRICT_BUCKET_THRESHOLDS["outcome"]["correct_outcome"])
    near_correct_outcome = (
        dc_acc >= STRICT_BUCKET_THRESHOLDS["outcome"]["near_correct_outcome"]
        and dc_acc < STRICT_BUCKET_THRESHOLDS["outcome"]["correct_outcome"]
    )
    wrong_outcome = _is_close(dc_acc, STRICT_BUCKET_THRESHOLDS["outcome"]["wrong_outcome"])
    low_outcome = dc_acc <= STRICT_BUCKET_THRESHOLDS["outcome"]["low_outcome"]

    strong_evidence_chain = (
        wbc >= STRICT_BUCKET_THRESHOLDS["evidence_chain"]["strong_evidence_chain"]
    )
    very_strong_evidence_chain = (
        wbc >= STRICT_BUCKET_THRESHOLDS["evidence_chain"]["very_strong_evidence_chain"]
    )
    perfect_evidence_chain = _is_close(
        wbc, STRICT_BUCKET_THRESHOLDS["evidence_chain"]["perfect_evidence_chain"]
    )
    weak_evidence_chain = wbc < STRICT_BUCKET_THRESHOLDS["evidence_chain"]["weak_evidence_chain"]
    very_weak_evidence_chain = (
        wbc < STRICT_BUCKET_THRESHOLDS["evidence_chain"]["very_weak_evidence_chain"]
    )

    strong_desire_alignment = (
        bd >= STRICT_BUCKET_THRESHOLDS["desire_alignment"]["strong_desire_alignment"]
    )
    weak_desire_alignment = bd < STRICT_BUCKET_THRESHOLDS["desire_alignment"]["weak_desire_alignment"]

    strong_intention_alignment = (
        it_align_soft >= STRICT_BUCKET_THRESHOLDS["intention_alignment"]["strong_intention_alignment"]
    )
    weak_intention_alignment = (
        it_align_soft < STRICT_BUCKET_THRESHOLDS["intention_alignment"]["weak_intention_alignment"]
    )

    labels: List[str] = []
    if correct_outcome and very_strong_evidence_chain and strong_desire_alignment and strong_intention_alignment:
        labels.append("trusted_clinical_reasoning")
    if correct_outcome and (not strong_evidence_chain or not strong_desire_alignment or not strong_intention_alignment):
        labels.append("answer_correct_but_process_untrusted")
    if wrong_outcome and strong_evidence_chain:
        labels.append("high_process_wrong_outcome")
    if wrong_outcome and strong_evidence_chain and strong_desire_alignment and strong_intention_alignment:
        labels.append("robust_process_wrong_outcome")
    if wrong_outcome and very_strong_evidence_chain:
        labels.append("very_high_process_wrong_outcome")
    if wrong_outcome and perfect_evidence_chain:
        labels.append("perfect_process_wrong_outcome")
    if correct_outcome and weak_evidence_chain:
        labels.append("weak_process_correct_outcome")
    if wrong_outcome and (weak_evidence_chain or weak_desire_alignment or weak_intention_alignment):
        labels.append("unsafe_failure")
    if near_correct_outcome:
        labels.append("near_correct_but_untrusted")

    primary_bucket = "intermediate_or_mixed"
    for bucket_name in PRIMARY_BUCKET_ORDER:
        if bucket_name in labels:
            primary_bucket = bucket_name
            break

    return {
        "primary_bucket": primary_bucket,
        "bucket_labels": labels,
        "bucket_audit": {
            "raw_metrics": {
                "DC_acc": round(dc_acc, 6),
                "WBC": round(wbc, 6),
                "BD": round(bd, 6),
                "IT_align_soft": round(it_align_soft, 6),
            },
            "flags": {
                "correct_outcome": correct_outcome,
                "near_correct_outcome": near_correct_outcome,
                "wrong_outcome": wrong_outcome,
                "low_outcome": low_outcome,
                "strong_evidence_chain": strong_evidence_chain,
                "very_strong_evidence_chain": very_strong_evidence_chain,
                "perfect_evidence_chain": perfect_evidence_chain,
                "weak_evidence_chain": weak_evidence_chain,
                "very_weak_evidence_chain": very_weak_evidence_chain,
                "strong_desire_alignment": strong_desire_alignment,
                "weak_desire_alignment": weak_desire_alignment,
                "strong_intention_alignment": strong_intention_alignment,
                "weak_intention_alignment": weak_intention_alignment,
            },
        },
    }


def _collaboration_audit(
    reasoning_row: Dict[str, Any],
    agent_trace: Dict[str, Any],
    gt_cluster_ids: Set[str],
) -> Dict[str, Any]:
    reasoning_steps = reasoning_row.get("reasoning_steps") or []
    speakers = _speaker_sequence_from_steps(reasoning_steps, agent_trace)
    implicit = _compute_implicit_collaboration_metrics(
        _implicit_collaboration_events(reasoning_row),
        gt_cluster_ids,
    )
    return {
        "explicit": {
            "active_speakers": _active_speakers(speakers),
            "speaker_count": len(_active_speakers(speakers)),
        },
        "implicit": implicit["audit"],
    }


def _bucket_summary_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total_cases = len(rows)
    summary: Dict[str, Any] = {}
    all_bucket_names = list(BUCKET_LABELS) + ["intermediate_or_mixed"]
    for bucket_name in all_bucket_names:
        bucket_rows = [row for row in rows if row.get("primary_bucket") == bucket_name]
        summary[bucket_name] = {
            "count": len(bucket_rows),
            "rate": round(_safe_div(len(bucket_rows), total_cases), 6),
            "case_ids": [str(row.get("case_id") or "") for row in bucket_rows],
            "example_case_ids": [str(row.get("case_id") or "") for row in bucket_rows[:10]],
            "mean_metrics": _aggregate_numeric(bucket_rows) if bucket_rows else {},
        }
    return summary


def _bucket_summary_by_group(grouped_rows: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    return {
        key: {
            "cases": len(rows),
            "buckets": _bucket_summary_rows(rows),
        }
        for key, rows in grouped_rows.items()
    }


def _bucket_sensitivity_audit(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total_cases = len(rows)

    def _count(predicate) -> Dict[str, float]:
        matched = sum(1 for row in rows if predicate(row))
        return {
            "count": matched,
            "rate": round(_safe_div(matched, total_cases), 6),
        }

    high_process = {}
    for threshold in SENSITIVITY_AUDIT_THRESHOLDS["high_process_wbc"]:
        label = "WBC_gte_{:g}".format(threshold).replace(".", "_")
        high_process[label] = {
            "any": _count(lambda row, t=threshold: float((row.get("metrics") or {}).get("WBC", 0.0)) >= t),
            "wrong_outcome": _count(
                lambda row, t=threshold: float((row.get("metrics") or {}).get("WBC", 0.0)) >= t
                and _is_close(float((row.get("metrics") or {}).get("DC_acc", 0.0)), 0.0)
            ),
            "low_outcome": _count(
                lambda row, t=threshold: float((row.get("metrics") or {}).get("WBC", 0.0)) >= t
                and float((row.get("metrics") or {}).get("DC_acc", 0.0))
                <= STRICT_BUCKET_THRESHOLDS["outcome"]["low_outcome"]
            ),
        }

    low_process = {}
    for threshold in SENSITIVITY_AUDIT_THRESHOLDS["low_process_wbc"]:
        label = "WBC_lt_{:g}".format(threshold).replace(".", "_")
        low_process[label] = {
            "any": _count(lambda row, t=threshold: float((row.get("metrics") or {}).get("WBC", 0.0)) < t),
            "correct_outcome": _count(
                lambda row, t=threshold: float((row.get("metrics") or {}).get("WBC", 0.0)) < t
                and _is_close(
                    float((row.get("metrics") or {}).get("DC_acc", 0.0)),
                    STRICT_BUCKET_THRESHOLDS["outcome"]["correct_outcome"],
                )
            ),
            "near_or_better_outcome": _count(
                lambda row, t=threshold: float((row.get("metrics") or {}).get("WBC", 0.0)) < t
                and float((row.get("metrics") or {}).get("DC_acc", 0.0))
                >= STRICT_BUCKET_THRESHOLDS["outcome"]["near_correct_outcome"]
            ),
        }

    diagnosis = {
        "DC_acc_eq_0": _count(
            lambda row: _is_close(float((row.get("metrics") or {}).get("DC_acc", 0.0)), 0.0)
        ),
        "DC_acc_lte_0_2": _count(
            lambda row: float((row.get("metrics") or {}).get("DC_acc", 0.0))
            <= STRICT_BUCKET_THRESHOLDS["outcome"]["low_outcome"]
        ),
        "DC_acc_gte_0_8": _count(
            lambda row: float((row.get("metrics") or {}).get("DC_acc", 0.0))
            >= STRICT_BUCKET_THRESHOLDS["outcome"]["near_correct_outcome"]
        ),
        "DC_acc_eq_1": _count(
            lambda row: _is_close(
                float((row.get("metrics") or {}).get("DC_acc", 0.0)),
                STRICT_BUCKET_THRESHOLDS["outcome"]["correct_outcome"],
            )
        ),
    }

    return {
        "high_process": high_process,
        "low_process": low_process,
        "diagnosis": diagnosis,
    }


def evaluate_cluster_metrics(
    cluster_comparison_path: str,
    reasoning_steps_path: str,
    agent_traces_path: str,
    case_output_path: str,
    summary_output_path: str,
) -> Dict[str, Any]:
    comparison_rows = list(iter_jsonl(cluster_comparison_path))
    reasoning_map = {
        "{}|{}".format(row.get("case_id"), row.get("stage")): row
        for row in iter_jsonl(reasoning_steps_path)
    }
    trace_map = {
        "{}|{}".format(row.get("case_id"), row.get("stage")): row
        for row in iter_jsonl(agent_traces_path)
    }

    case_rows: List[Dict[str, Any]] = []
    for comparison in comparison_rows:
        key = "{}|{}".format(comparison.get("case_id"), comparison.get("stage"))
        reasoning_row = reasoning_map.get(key, {})
        agent_trace = trace_map.get(key, {})

        metrics = _compute_reasoning_metrics(comparison, reasoning_row, agent_trace)
        gt_cluster_ids = {
            str(cluster.get("cluster_id") or "")
            for cluster in (comparison.get("cluster_comparisons") or [])
            if str(cluster.get("cluster_id") or "").strip()
        }
        diagnosis_evaluation = (
            _evaluate_diagnosis(agent_trace, comparison) if agent_trace else {}
        )
        bucket_info = _assign_strict_bucket_labels(metrics)
        case_rows.append(
            {
                "trace_id": str((reasoning_row or {}).get("trace_id") or (agent_trace or {}).get("trace_id") or ""),
                "run_id": str((reasoning_row or {}).get("run_id") or (agent_trace or {}).get("run_id") or ""),
                "case_id": str(comparison.get("case_id") or ""),
                "stage": str(comparison.get("stage") or ""),
                "model": str(comparison.get("model") or (reasoning_row or {}).get("model") or ""),
                "architecture": str(comparison.get("architecture") or (reasoning_row or {}).get("architecture") or ""),
                "metrics": metrics,
                "cluster_comparisons": comparison.get("cluster_comparisons") or [],
                "desire_comparisons": comparison.get("desire_comparisons") or [],
                "intention_alignment": comparison.get("intention_alignment") or {},
                "intention_soft_alignment_audit": comparison.get("intention_soft_alignment_audit") or {},
                "atomic_coverage_audit": comparison.get("atomic_coverage_audit") or {},
                "collaboration_audit": _collaboration_audit(reasoning_row, agent_trace, gt_cluster_ids),
                "diagnosis_evaluation": diagnosis_evaluation,
                "primary_bucket": bucket_info["primary_bucket"],
                "bucket_labels": bucket_info["bucket_labels"],
                "bucket_audit": bucket_info["bucket_audit"],
            }
        )

    write_jsonl(case_output_path, case_rows)

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in case_rows:
        grouped[_group_key(row)].append(row)

    summary = {
        "input": {
            "cluster_comparison_path": cluster_comparison_path,
            "reasoning_steps_path": reasoning_steps_path,
            "agent_traces_path": agent_traces_path,
            "case_output_path": case_output_path,
        },
        "totals": {
            "cases": len(case_rows),
        },
        "bucket_thresholds": _bucket_thresholds_payload(),
        "metrics_overall": _aggregate_numeric(case_rows),
        "metrics_by_group": {
            key: {"cases": len(rows), "metrics": _aggregate_numeric(rows)} for key, rows in grouped.items()
        },
        "bucket_summary": _bucket_summary_rows(case_rows),
        "bucket_summary_by_group": _bucket_summary_by_group(grouped),
        "bucket_sensitivity_audit": _bucket_sensitivity_audit(case_rows),
        "metrics_per_case": [
            {
                "case_id": row.get("case_id"),
                "trace_id": row.get("trace_id"),
                "run_id": row.get("run_id"),
                "stage": row.get("stage"),
                "model": row.get("model"),
                "architecture": row.get("architecture"),
                "metrics": row.get("metrics") or {},
                "diagnosis_evaluation": row.get("diagnosis_evaluation") or {},
                "atomic_coverage_audit": row.get("atomic_coverage_audit") or {},
                "primary_bucket": row.get("primary_bucket"),
                "bucket_labels": row.get("bucket_labels") or [],
            }
            for row in case_rows
        ],
    }
    write_json(summary_output_path, summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate cluster-aware benchmark v2 metrics.")
    parser.add_argument("--cluster_comparison_path", required=True)
    parser.add_argument("--reasoning_steps_path", required=True)
    parser.add_argument("--agent_traces_path", required=True)
    parser.add_argument("--case_output_path", required=True)
    parser.add_argument("--summary_output_path", required=True)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    summary = evaluate_cluster_metrics(
        cluster_comparison_path=args.cluster_comparison_path,
        reasoning_steps_path=args.reasoning_steps_path,
        agent_traces_path=args.agent_traces_path,
        case_output_path=args.case_output_path,
        summary_output_path=args.summary_output_path,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
