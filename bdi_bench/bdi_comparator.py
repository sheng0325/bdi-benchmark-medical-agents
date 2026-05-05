"""BDI Comparator - Step 3 of the 4-step pipeline.

匹配机制：
- belief / desire semantic match: full-volume LLM judge
- intention alignment: rule-based sequence alignment
"""

import time
from typing import Any, Dict, List, Optional, Set, Tuple

from tqdm import tqdm

from .agent_turns import agent_dialogue_turns
from .constants import GT_COMPARISON_DEFAULTS
from .io_utils import iter_jsonl, write_jsonl
from .llm_client import LLMConfig, generate_json, load_llm_config_by_tag
from .prompt_templates import (
    LLM_JUDGE_SYSTEM_PROMPT,
    build_llm_belief_judge_prompt,
    build_llm_diagnosis_judge_prompt,
    build_llm_desire_judge_prompt,
)
from .text_utils import lexical_overlap_score, make_concept_id


def _normalize_belief_text(text: str) -> str:
    """Normalize belief text for comparison."""
    if not text:
        return ""
    return " ".join(text.lower().split())


def _extract_agent_bdi_from_trace(trace: Dict) -> Dict:
    """Extract aggregated BDI from agent trace turns.

    Args:
        trace: Agent trace dict with 'turns' field

    Returns:
        Dict with 'beliefs', 'desires', 'intentions' fields
    """
    turns = agent_dialogue_turns(trace.get("turns") or [])

    all_beliefs = []
    all_desires = []
    all_intentions = []
    seen_belief_ids = set()
    seen_desire_ids = set()

    for turn in turns:
        bdi_state = turn.get("bdi_state") or {}

        for belief in bdi_state.get("beliefs_supported") or []:
            belief_id = belief.get("belief_id")
            dedup_key = (
                belief_id
                or belief.get("concept_id")
                or make_concept_id(str(belief.get("text", "")))
            )
            if dedup_key not in seen_belief_ids:
                seen_belief_ids.add(dedup_key)
                all_beliefs.append(belief)

        for desire in bdi_state.get("desires") or []:
            desire_id = desire.get("desire_id")
            dedup_key = (
                desire_id
                or desire.get("concept_id")
                or make_concept_id(str(desire.get("text", "")))
            )
            if dedup_key not in seen_desire_ids:
                seen_desire_ids.add(dedup_key)
                all_desires.append(desire)

        intention = bdi_state.get("intention_label")
        if intention:
            intention_dict = {"intention_label": intention}
            if intention not in [i.get("intention_label") for i in all_intentions]:
                all_intentions.append(intention_dict)

    return {
        "beliefs": all_beliefs,
        "desires": all_desires,
        "intentions": all_intentions,
    }


def _l1_match(gt_text: str, agent_text: str) -> bool:
    """L1: Exact string match after normalization."""
    return _normalize_belief_text(gt_text) == _normalize_belief_text(agent_text)


def _l2_similarity(gt_text: str, agent_text: str) -> float:
    """L2: Lexical overlap score in [0, 1]."""
    return lexical_overlap_score(gt_text, agent_text)


def _l3_judge_belief(
    gt_belief: str,
    agent_belief: str,
    model_cfg: LLMConfig,
    diagnosis_context: str = "",
) -> Tuple[Optional[int], Dict[str, Any]]:
    """L3: Use LLM to judge if two beliefs represent the same finding."""
    prompt = build_llm_belief_judge_prompt(
        gt_belief=gt_belief,
        agent_belief=agent_belief,
        diagnosis_context=diagnosis_context,
    )

    result, meta = generate_json(
        prompt=prompt,
        schema_name="belief_judge",
        model_cfg=model_cfg,
        system_prompt=LLM_JUDGE_SYSTEM_PROMPT,
    )

    if result is None:
        return None, meta

    score = result.get("score")
    if isinstance(score, (int, float)):
        return int(score), meta

    return None, meta


def _l3_judge_desire(
    gt_desire: str,
    agent_desire: str,
    model_cfg: LLMConfig,
) -> Tuple[Optional[int], Dict[str, Any]]:
    """L3: Use LLM to judge if two desires represent the same intent."""
    prompt = build_llm_desire_judge_prompt(
        gt_desire=gt_desire,
        agent_desire=agent_desire,
    )

    result, meta = generate_json(
        prompt=prompt,
        schema_name="desire_judge",
        model_cfg=model_cfg,
        system_prompt=LLM_JUDGE_SYSTEM_PROMPT,
    )

    if result is None:
        return None, meta

    score = result.get("score")
    if isinstance(score, (int, float)):
        return int(score), meta

    return None, meta


def _l3_judge_diagnosis(
    ground_truth: str,
    candidate_diagnosis: str,
    model_cfg: LLMConfig,
) -> Tuple[Optional[int], Dict[str, Any]]:
    """L3: Use LLM to score final diagnosis semantic equivalence."""
    prompt = build_llm_diagnosis_judge_prompt(
        ground_truth=ground_truth,
        candidate_diagnosis=candidate_diagnosis,
    )

    result, meta = generate_json(
        prompt=prompt,
        schema_name="diagnosis_judge",
        model_cfg=model_cfg,
        system_prompt=LLM_JUDGE_SYSTEM_PROMPT,
    )

    if result is None:
        return None, meta

    score = result.get("score")
    if isinstance(score, (int, float)):
        return int(score), meta

    return None, meta


def _compare_single_belief_l2_only(
    gt_belief: Dict,
    agent_beliefs: List[Dict],
    l2_threshold: float,
) -> Dict[str, Any]:
    """Compare a single GT belief using L1+L2 only (L3 fallback when quota exhausted)."""
    gt_text = str(gt_belief.get("text") or "")
    gt_evidence_ids = gt_belief.get("evidence_ids") or []

    best_match = None
    best_score = 0.0
    best_layer = 0

    for agent_belief in agent_beliefs:
        agent_text = str(agent_belief.get("text") or "")

        if _l1_match(gt_text, agent_text):
            return {
                "gt_belief": gt_text,
                "matched_agent_belief": agent_text,
                "match_score": 5,
                "match_layer": 1,
                "match_method": "l2_fallback",
                "gt_evidence_ids": gt_evidence_ids,
                "agent_evidence_ids": agent_belief.get("evidence_ids")
                or agent_belief.get("candidate_evidence_ids")
                or [],
                "matched": True,
                "l3_calls": 0,
            }

        l2_score = _l2_similarity(gt_text, agent_text)

        if l2_score >= l2_threshold:
            if l2_score > best_score:
                best_score = l2_score
                best_match = agent_text
                best_layer = 2

    return {
        "gt_belief": gt_text,
        "matched_agent_belief": best_match,
        "match_score": best_score,
        "match_layer": best_layer,
        "match_method": "l2_fallback",
        "gt_evidence_ids": gt_evidence_ids,
        "agent_evidence_ids": [],
        "matched": best_match is not None,
        "l3_calls": 0,
    }


def _compare_single_desire_l2_only(
    gt_desire: Dict,
    agent_desires: List[Dict],
    l2_threshold: float,
) -> Dict[str, Any]:
    """Compare a single GT desire using L1+L2 only (L3 fallback when quota exhausted)."""
    gt_text = str(gt_desire.get("text") or "")
    gt_type = str(gt_desire.get("desire_type") or "")

    best_match = None
    best_score = 0.0
    best_layer = 0

    for agent_desire in agent_desires:
        agent_text = str(agent_desire.get("text") or "")

        if _l1_match(gt_text, agent_text):
            return {
                "gt_desire": gt_text,
                "gt_desire_type": gt_type,
                "matched_agent_desire": agent_text,
                "match_score": 5,
                "match_layer": 1,
                "match_method": "l2_fallback",
                "matched": True,
                "l3_calls": 0,
            }

        l2_score = _l2_similarity(gt_text, agent_text)

        if l2_score >= l2_threshold:
            if l2_score > best_score:
                best_score = l2_score
                best_match = agent_text
                best_layer = 2

    return {
        "gt_desire": gt_text,
        "gt_desire_type": gt_type,
        "matched_agent_desire": best_match,
        "match_score": best_score,
        "match_layer": best_layer,
        "match_method": "l2_fallback",
        "matched": best_match is not None,
        "l3_calls": 0,
    }


def _compare_single_belief(
    gt_belief: Dict,
    agent_beliefs: List[Dict],
    model_cfg: LLMConfig,
    l2_threshold: float,
    l3_range_low: float,
    l3_range_high: float,
    l3_score_threshold: int,
    diagnosis_context: str = "",
) -> Dict[str, Any]:
    """Compare a single GT belief against all agent beliefs using LLM semantic judge."""
    gt_text = str(gt_belief.get("text") or "")
    gt_evidence_ids = gt_belief.get("evidence_ids") or []

    best_match = None
    best_score = 0
    best_layer = 0
    best_agent_evidence_ids: List[str] = []
    l3_calls = 0

    for agent_belief in agent_beliefs:
        agent_text = str(agent_belief.get("text") or "")
        l3_score, _ = _l3_judge_belief(
            gt_belief=gt_text,
            agent_belief=agent_text,
            model_cfg=model_cfg,
            diagnosis_context=diagnosis_context,
        )
        l3_calls += 1

        if l3_score is not None and l3_score >= l3_score_threshold:
            if l3_score > best_score:
                best_score = l3_score
                best_match = agent_text
                best_layer = 3
                best_agent_evidence_ids = (
                    agent_belief.get("evidence_ids")
                    or agent_belief.get("candidate_evidence_ids")
                    or []
                )

    return {
        "gt_belief": gt_text,
        "matched_agent_belief": best_match,
        "match_score": best_score,
        "match_layer": best_layer,
        "match_method": "llm_semantic",
        "gt_evidence_ids": gt_evidence_ids,
        "agent_evidence_ids": best_agent_evidence_ids,
        "matched": best_match is not None,
        "l3_calls": l3_calls,
    }


def _compare_single_desire(
    gt_desire: Dict,
    agent_desires: List[Dict],
    model_cfg: LLMConfig,
    l2_threshold: float,
    l3_range_low: float,
    l3_range_high: float,
    l3_score_threshold: int,
) -> Dict[str, Any]:
    """Compare a single GT desire against all agent desires using LLM semantic judge."""
    gt_text = str(gt_desire.get("text") or "")
    gt_type = str(gt_desire.get("desire_type") or "")

    best_match = None
    best_score = 0
    best_layer = 0
    l3_calls = 0

    for agent_desire in agent_desires:
        agent_text = str(agent_desire.get("text") or "")
        l3_score, _ = _l3_judge_desire(
            gt_desire=gt_text,
            agent_desire=agent_text,
            model_cfg=model_cfg,
        )
        l3_calls += 1

        if l3_score is not None and l3_score >= l3_score_threshold:
            if l3_score > best_score:
                best_score = l3_score
                best_match = agent_text
                best_layer = 3

    return {
        "gt_desire": gt_text,
        "gt_desire_type": gt_type,
        "matched_agent_desire": best_match,
        "match_score": best_score,
        "match_layer": best_layer,
        "match_method": "llm_semantic",
        "matched": best_match is not None,
        "l3_calls": l3_calls,
    }


def _align_intentions(
    gt_intentions: List[Dict],
    agent_intentions: List[Dict],
) -> Dict[str, Any]:
    """
    Align intentions using sequence alignment.
    Returns alignment statistics and matched pairs.
    """
    gt_labels = [str(i.get("intention_label") or "other") for i in gt_intentions]
    agent_labels = [str(i.get("intention_label") or "other") for i in agent_intentions]

    if not gt_labels or not agent_labels:
        return {
            "gt_intentions": gt_labels,
            "agent_intentions": agent_labels,
            "aligned_pairs": [],
            "alignment_score": 0.0,
        }

    # Simple longest common subsequence approach
    m, n = len(gt_labels), len(agent_labels)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if gt_labels[i - 1] == agent_labels[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_length = dp[m][n]
    alignment_score = lcs_length / max(m, n) if max(m, n) > 0 else 0.0

    aligned_pairs = []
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

    return {
        "gt_intentions": gt_labels,
        "agent_intentions": agent_labels,
        "aligned_pairs": aligned_pairs,
        "alignment_score": round(alignment_score, 6),
        "lcs_length": lcs_length,
    }


def compare_gt_agent_bdi(
    gt_bdi: Dict,
    agent_bdi: Dict,
    model_cfg: LLMConfig,
    l2_threshold: Optional[float] = None,
    l3_range_low: Optional[float] = None,
    l3_range_high: Optional[float] = None,
    l3_score_threshold: Optional[int] = None,
    max_l3_calls: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Compare GT BDI with Agent BDI.

    Args:
        gt_bdi: Ground truth BDI dict
        agent_bdi: Agent BDI dict from trace
        model_cfg: LLM config for L3 judge
        l2_threshold: L2 similarity threshold (default from constants)
        l3_range_low: L3 range lower bound (default from constants)
        l3_range_high: L3 range upper bound (default from constants)
        l3_score_threshold: L3 score threshold for match (default 4)
        max_l3_calls: Maximum L3 calls per case (default from constants)

    Returns:
        Comparison result dict
    """
    if l2_threshold is None:
        l2_threshold = GT_COMPARISON_DEFAULTS.get("l2_similarity_threshold", 0.6)
    if l3_range_low is None:
        l3_range_low = GT_COMPARISON_DEFAULTS.get("l3_range_low", 0.3)
    if l3_range_high is None:
        l3_range_high = GT_COMPARISON_DEFAULTS.get("l3_range_high", 0.7)
    if l3_score_threshold is None:
        l3_score_threshold = int(GT_COMPARISON_DEFAULTS.get("l3_score_threshold", 4))
    if max_l3_calls is None:
        max_l3_calls = int(GT_COMPARISON_DEFAULTS.get("l3_max_calls_per_case", 50))

    case_id = str(gt_bdi.get("case_id") or agent_bdi.get("case_id") or "")
    stage = str(gt_bdi.get("stage") or agent_bdi.get("stage") or "inital")
    diagnosis_context = str(gt_bdi.get("ground_truth") or "")

    gt_beliefs = gt_bdi.get("gt_beliefs") or []
    gt_desires = gt_bdi.get("gt_desires") or []
    gt_intentions = gt_bdi.get("gt_intentions") or []

    agent_beliefs = agent_bdi.get("beliefs") or agent_bdi.get("beliefs_supported") or []
    agent_desires = agent_bdi.get("desires") or []
    agent_intentions = agent_bdi.get("intentions") or []

    # Compare beliefs with full-volume LLM semantic judge
    belief_comparisons = []
    total_l3_calls = 0

    for gt_belief in gt_beliefs:
        comparison = _compare_single_belief(
            gt_belief=gt_belief,
            agent_beliefs=agent_beliefs,
            model_cfg=model_cfg,
            l2_threshold=l2_threshold,
            l3_range_low=l3_range_low,
            l3_range_high=l3_range_high,
            l3_score_threshold=l3_score_threshold,
            diagnosis_context=diagnosis_context,
        )
        total_l3_calls += comparison.get("l3_calls", 0)
        belief_comparisons.append(comparison)

    # Compare desires with full-volume LLM semantic judge
    desire_comparisons = []

    for gt_desire in gt_desires:
        comparison = _compare_single_desire(
            gt_desire=gt_desire,
            agent_desires=agent_desires,
            model_cfg=model_cfg,
            l2_threshold=l2_threshold,
            l3_range_low=l3_range_low,
            l3_range_high=l3_range_high,
            l3_score_threshold=l3_score_threshold,
        )
        total_l3_calls += comparison.get("l3_calls", 0)
        desire_comparisons.append(comparison)

    # Align intentions
    intention_alignment = _align_intentions(gt_intentions, agent_intentions)

    # Compute metrics
    matched_beliefs = sum(1 for c in belief_comparisons if c.get("matched"))
    matched_desires = sum(1 for c in desire_comparisons if c.get("matched"))

    bc = matched_beliefs / len(gt_beliefs) if gt_beliefs else 0.0
    bd = matched_desires / len(gt_desires) if gt_desires else 0.0
    bf = 1.0 - bc  # Belief gap = uncovered beliefs

    result = {
        "case_id": case_id,
        "stage": stage,
        "ground_truth": diagnosis_context,
        "gt_belief_count": len(gt_beliefs),
        "gt_desire_count": len(gt_desires),
        "agent_belief_count": len(agent_beliefs),
        "agent_desire_count": len(agent_desires),
        "belief_comparisons": belief_comparisons,
        "desire_comparisons": desire_comparisons,
        "intention_alignment": intention_alignment,
        "metrics": {
            "BC": round(bc, 6),
            "BD": round(bd, 6),
            "BF": round(bf, 6),
            "IT_align": round(intention_alignment.get("alignment_score", 0.0), 6),
        },
        "l3_calls_total": total_l3_calls,
        "comparison_params": {
            "semantic_compare_mode": "llm_full",
            "intention_compare_mode": "rule_sequence_alignment",
            "l2_threshold": l2_threshold,
            "l3_range_low": l3_range_low,
            "l3_range_high": l3_range_high,
            "l3_score_threshold": l3_score_threshold,
        },
    }

    return result


def run_bdi_comparison(
    gt_bdi_path: str,
    agent_traces_path: str,
    output_path: str,
    config_list_path: str,
    model_tag: str,
    temperature: float = 0.0,
    l2_threshold: Optional[float] = None,
    l3_range_low: Optional[float] = None,
    l3_range_high: Optional[float] = None,
    request_interval_sec: float = 0.0,
    limit: Optional[int] = None,
    batch_start: int = 0,
    batch_size: int = 0,
) -> Dict[str, Any]:
    """
    Run BDI comparison between GT and Agent BDI.

    Args:
        gt_bdi_path: Path to GT BDI JSONL
        agent_traces_path: Path to agent traces JSONL
        output_path: Path to output comparison JSONL
        config_list_path: Path to config_list.json
        model_tag: Tag for LLM config
        temperature: LLM temperature
        l2_threshold: L2 similarity threshold
        l3_range_low: L3 range lower bound
        l3_range_high: L3 range upper bound
        request_interval_sec: Seconds to wait between API requests (anti-throttle)
        limit: Maximum cases to process
        batch_start: Start index for batch processing (0-based, inclusive)
        batch_size: Number of traces in this batch (0 = all remaining after batch_start)

    Returns:
        Summary dict
    """
    model_cfg = load_llm_config_by_tag(
        tag=model_tag,
        config_list_path=config_list_path,
        temperature=temperature,
        request_interval_sec=request_interval_sec,
    )

    gt_bdi_map = {}
    for row in iter_jsonl(gt_bdi_path):
        key = "{}|{}".format(row.get("case_id"), row.get("stage"))
        gt_bdi_map[key] = row

    agent_traces = list(iter_jsonl(agent_traces_path))
    if batch_start > 0:
        agent_traces = agent_traces[batch_start:]
    if batch_size > 0:
        agent_traces = agent_traces[:batch_size]
    if limit:
        agent_traces = agent_traces[:limit]

    comparisons = []
    total_l3_calls = 0

    for idx, trace in enumerate(tqdm(agent_traces, desc="Comparing BDI", unit="case")):
        case_id = str(trace.get("case_id") or "")
        stage = str(trace.get("stage") or "inital")
        key = "{}|{}".format(case_id, stage)

        gt_bdi = gt_bdi_map.get(key)
        if not gt_bdi:
            continue

        agent_bdi = _extract_agent_bdi_from_trace(trace)

        comparison = compare_gt_agent_bdi(
            gt_bdi=gt_bdi,
            agent_bdi=agent_bdi,
            model_cfg=model_cfg,
            l2_threshold=l2_threshold,
            l3_range_low=l3_range_low,
            l3_range_high=l3_range_high,
        )

        comparison["_original_index"] = trace.get("_original_index", batch_start + idx)
        comparisons.append(comparison)
        total_l3_calls += comparison.get("l3_calls_total", 0)

    if comparisons:
        write_jsonl(output_path, comparisons)

    avg_bc = (
        sum(c.get("metrics", {}).get("BC", 0) for c in comparisons) / len(comparisons)
        if comparisons
        else 0.0
    )
    avg_bd = (
        sum(c.get("metrics", {}).get("BD", 0) for c in comparisons) / len(comparisons)
        if comparisons
        else 0.0
    )

    summary = {
        "gt_bdi_path": gt_bdi_path,
        "agent_traces_path": agent_traces_path,
        "output_path": output_path,
        "model_tag": model_tag,
        "model": model_cfg.model,
        "temperature": temperature,
        "total_cases": len(comparisons),
        "total_l3_calls": total_l3_calls,
        "avg_BC": round(avg_bc, 6),
        "avg_BD": round(avg_bd, 6),
    }

    return summary
