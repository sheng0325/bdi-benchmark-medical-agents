"""Rule-based sidecar extraction for Belief / Desire / Intention."""

import re
from typing import Dict, List, Tuple

from .constants import INTENTION_LABELS, OTHER_INTENTION_LABEL
from .io_utils import iter_jsonl, write_jsonl
from .text_utils import lexical_overlap_score, make_concept_id, sentence_split_with_spans


def _build_case_index(case_jsonl_path: str) -> Dict[Tuple[str, str], Dict]:
    idx: Dict[Tuple[str, str], Dict] = {}
    for row in iter_jsonl(case_jsonl_path):
        idx[(str(row.get("case_id")), row.get("stage"))] = row
    return idx


def _certainty(text: str) -> float:
    t = text.lower()
    if any(k in t for k in ["confirmed", "definite", "certain"]):
        return 0.90
    if any(k in t for k in ["highly likely", "very likely"]):
        return 0.80
    if any(k in t for k in ["likely", "suggest", "indicate"]):
        return 0.70
    if any(k in t for k in ["possible", "may", "might"]):
        return 0.55
    return 0.60


def _polarity(text: str) -> str:
    return "deny" if re.search(r"\b(no|not|without|unlikely|rule out)\b", text.lower()) else "affirm"


def _retrieve_candidate_evidence_ids(sentence: str, evidence_bank: List[Dict], top_k: int = 3) -> List[str]:
    scored: List[Tuple[str, float]] = []
    for ev in evidence_bank:
        score = lexical_overlap_score(sentence, ev.get("sentence_text", ""))
        if score > 0:
            scored.append((ev["evidence_id"], score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [eid for eid, _ in scored[:top_k]]


def _extract_beliefs(content: str, run_id: str, turn_id: int, evidence_bank: List[Dict]) -> List[Dict]:
    candidates = []
    cues = [
        "diagnosis",
        "likely",
        "suggest",
        "indicate",
        "consistent",
        "evidence",
        "finding",
        "differential",
        "most likely",
    ]
    for sentence, _, _ in sentence_split_with_spans(content):
        if len(sentence) < 20:
            continue
        if any(cue in sentence.lower() for cue in cues):
            candidates.append(sentence)
    if not candidates:
        candidates = [s for s, _, _ in sentence_split_with_spans(content)[:2]]

    beliefs = []
    for i, sentence in enumerate(candidates[:5]):
        candidate_ids = _retrieve_candidate_evidence_ids(sentence, evidence_bank, top_k=3)
        beliefs.append(
            {
                "belief_id": "{}:t{}:b{}".format(run_id, turn_id, i),
                "text": sentence,
                "concept_id": make_concept_id(sentence),
                "polarity": _polarity(sentence),
                "certainty": _certainty(sentence),
                "candidate_evidence_ids": candidate_ids,
            }
        )
    return beliefs


def _classify_desire_type(sentence: str) -> str:
    s = sentence.lower()
    if any(k in s for k in ["test", "mri", "ct", "lab", "biopsy", "workup"]):
        return "test"
    if any(k in s for k in ["diagnosis", "differential", "most likely"]):
        return "diagnosis"
    if any(k in s for k in ["consensus", "agree", "alignment"]):
        return "consensus"
    if any(k in s for k in ["challenge", "disagree", "counter"]):
        return "challenge"
    return "other"


def _extract_desires(content: str, run_id: str, turn_id: int) -> List[Dict]:
    desire_cues = ["should", "need to", "must", "recommend", "consider", "plan", "next step", "let's"]
    candidates = []
    for sentence, _, _ in sentence_split_with_spans(content):
        if any(c in sentence.lower() for c in desire_cues):
            candidates.append(sentence)
    desires = []
    for i, sentence in enumerate(candidates[:5]):
        lower = sentence.lower()
        status = "resolved" if any(k in lower for k in ["resolved", "completed", "done"]) else "proposed"
        priority = "high" if any(k in lower for k in ["urgent", "immediate", "must"]) else "medium"
        desires.append(
            {
                "desire_id": "{}:t{}:d{}".format(run_id, turn_id, i),
                "text": sentence,
                "desire_type": _classify_desire_type(sentence),
                "priority": priority,
                "status": status,
            }
        )
    return desires


def _infer_intention_label(content: str, turn_id: int) -> Tuple[str, str]:
    text = content.lower()
    if any(k in text for k in ["terminate", "final diagnosis", "final evaluation", "final consensus"]):
        return "finalization", "finalization_cue"
    if any(k in text for k in ["consensus", "aligned", "agreement"]):
        return "consensus_building", "consensus_cue"
    if any(k in text for k in ["challenge", "rebut", "counter", "disagree", "however"]):
        return "challenge_or_rebuttal", "challenge_cue"
    if any(k in text for k in ["differential", "refine"]):
        return "differential_refinement", "differential_cue"
    if any(k in text for k in ["interpret", "indicates", "shows that", "suggests that"]):
        return "evidence_interpretation", "interpretation_cue"
    if any(k in text for k in ["recommend", "test", "workup"]):
        return "evidence_request_or_test_plan", "test_plan_cue"
    if any(k in text for k in ["most likely diagnosis", "diagnosis", "hypothesis"]):
        return "hypothesis_generation", "hypothesis_cue"
    if turn_id == 1:
        return "frame_problem", "first_turn_default"
    return OTHER_INTENTION_LABEL, "fallback_other"


def extract_turn_bdi(raw_traces_path: str, case_jsonl_path: str, output_path: str) -> Dict:
    case_idx = _build_case_index(case_jsonl_path)
    out_rows: List[Dict] = []
    success = 0
    errors = 0
    other_intentions = 0

    for row in iter_jsonl(raw_traces_path):
        try:
            key = (str(row.get("case_id")), row.get("stage"))
            case = case_idx.get(key, {})
            evidence_bank = case.get("evidence_bank", [])
            content = row.get("content", "") or ""
            run_id = row.get("run_id", "unknown_run")
            turn_id = int(row.get("turn_id", 0))

            beliefs = _extract_beliefs(content, run_id, turn_id, evidence_bank)
            desires = _extract_desires(content, run_id, turn_id)
            label, reason = _infer_intention_label(content, turn_id)
            if label == OTHER_INTENTION_LABEL:
                other_intentions += 1

            intentions = [
                {
                    "intention_label": label,
                    "target_goal": "diagnosis_consensus",
                    "action_span": content[:180],
                    "rationale_short": reason,
                }
            ]

            confidence = 0.85
            if row.get("speaker_id") == "Unknown":
                confidence -= 0.20
            if not beliefs:
                confidence -= 0.10
            confidence = max(0.20, min(0.95, confidence))

            out = dict(row)
            out.update(
                {
                    "beliefs": beliefs,
                    "desires": desires,
                    "intentions": intentions,
                    "extract_confidence": confidence,
                    "parser_status": "success",
                    "prompt_version": "bdi_extract_rule_v1",
                    "model_version": "rule_based_v1",
                    "extract_method": "rule_v1",
                    "api_model": None,
                    "api_provider": None,
                    "retry_count": 0,
                    "json_repair_applied": False,
                    "error_type": None,
                }
            )
            out_rows.append(out)
            success += 1
        except Exception:
            errors += 1
            out = dict(row)
            out.update(
                {
                    "beliefs": [],
                    "desires": [],
                    "intentions": [],
                    "extract_confidence": 0.0,
                    "parser_status": "error",
                    "prompt_version": "bdi_extract_rule_v1",
                    "model_version": "rule_based_v1",
                    "extract_method": "rule_v1",
                    "api_model": None,
                    "api_provider": None,
                    "retry_count": 0,
                    "json_repair_applied": False,
                    "error_type": "rule_exception",
                }
            )
            out_rows.append(out)

    write_jsonl(output_path, out_rows)
    summary = {
        "raw_traces_path": raw_traces_path,
        "case_jsonl_path": case_jsonl_path,
        "output_path": output_path,
        "turns_total": len(out_rows),
        "turns_success": success,
        "turns_error": errors,
        "intention_other_count": other_intentions,
        "intention_other_rate": (other_intentions / len(out_rows)) if out_rows else 0.0,
    }
    return summary
