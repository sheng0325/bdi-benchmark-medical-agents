"""LLM-based grounding verifier for extracted beliefs."""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from .io_utils import iter_jsonl, write_jsonl
from .llm_client import LLMConfig, generate_json
from .prompt_templates import VERIFY_SYSTEM_PROMPT, build_verify_belief_prompt
from .text_utils import hybrid_overlap_score


def _build_case_index(case_jsonl_path: str) -> Dict[Tuple[str, str], Dict]:
    idx: Dict[Tuple[str, str], Dict] = {}
    for row in iter_jsonl(case_jsonl_path):
        idx[(str(row.get("case_id")), row.get("stage"))] = row
    return idx


def _retrieve_top_evidence(evidence_bank: List[Dict], text: str, top_k: int) -> List[Dict]:
    scored = []
    for ev in evidence_bank:
        score = hybrid_overlap_score(text, ev.get("sentence_text", ""), ev.get("section"))
        if score > 0:
            scored.append((ev, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [ev for ev, _ in scored[:top_k]]


def _resolve_candidate_evidences(
    belief: Dict,
    evidence_bank: List[Dict],
    ev_map: Dict[str, Dict],
    candidate_top_k: int,
) -> List[Dict]:
    btext = belief.get("text", "") or ""
    resolved: List[Dict] = []
    seen = set()

    # Prefer extractor-provided candidates first.
    for eid in belief.get("candidate_evidence_ids") or []:
        if not isinstance(eid, str):
            continue
        ev = ev_map.get(eid)
        if not ev:
            continue
        if eid in seen:
            continue
        resolved.append(ev)
        seen.add(eid)
        if len(resolved) >= candidate_top_k:
            return resolved

    # Backfill with lexical retrieval only when missing/insufficient.
    for ev in _retrieve_top_evidence(evidence_bank, btext, top_k=candidate_top_k):
        eid = ev.get("evidence_id")
        if not isinstance(eid, str):
            continue
        if eid in seen:
            continue
        resolved.append(ev)
        seen.add(eid)
        if len(resolved) >= candidate_top_k:
            break
    return resolved


def _label_from_score(score: float, support_tau: float, partial_tau: float) -> str:
    if score >= support_tau:
        return "supported"
    if score >= partial_tau:
        return "partial"
    return "unsupported"


def _format_turn_progress(case_id: str, stage: object, turn_id: object, belief_idx: int, belief_total: int) -> Dict[str, str]:
    progress = "-" if belief_total <= 0 else "{}/{}".format(belief_idx, belief_total)
    return {
        "case": case_id,
        "stage": str(stage or ""),
        "turn": str(turn_id),
        "belief": progress,
    }


def verify_grounding_llm(
    extracted_path: str,
    case_jsonl_path: str,
    output_path: str,
    llm_cfg: LLMConfig,
    support_tau: float = 0.70,
    partial_tau: float = 0.40,
    candidate_top_k: int = 8,
    max_retries: int = 3,
    max_cases: int = 0,
    link_policy: str = "strict",
) -> Dict:
    if link_policy not in {"strict", "trace"}:
        raise ValueError("Unsupported link_policy: {}".format(link_policy))

    case_idx = _build_case_index(case_jsonl_path)
    out_rows: List[Dict] = []

    total_beliefs = 0
    supported = 0
    partial = 0
    unsupported = 0
    retry_total = 0
    json_repair_total = 0
    error_type_counts: Dict[str, int] = defaultdict(int)

    selected_case_ids = set()
    if max_cases > 0:
        seen = []
        for row in iter_jsonl(extracted_path):
            cid = str(row.get("case_id"))
            if cid not in selected_case_ids:
                selected_case_ids.add(cid)
                seen.append(cid)
                if len(seen) >= max_cases:
                    break

    source_rows: List[Dict] = []
    for row in iter_jsonl(extracted_path):
        case_id = str(row.get("case_id"))
        if selected_case_ids and case_id not in selected_case_ids:
            continue
        source_rows.append(row)

    progress = tqdm(source_rows, desc="LLM Verify", unit="turn")
    for row in progress:
        case_id = str(row.get("case_id"))
        key = (case_id, row.get("stage"))
        case = case_idx.get(key, {})
        evidence_bank = case.get("evidence_bank", [])
        ev_map = {ev["evidence_id"]: ev for ev in evidence_bank}

        beliefs = row.get("beliefs", []) or []
        turn_id = row.get("turn_id", 0)
        progress.set_postfix(_format_turn_progress(case_id, row.get("stage"), turn_id, 0, len(beliefs)), refresh=False)
        verified_ids_union = set()
        scores = []
        labels = []

        row_retry = 0
        row_repair = False
        row_error: Optional[str] = None

        for belief_idx, belief in enumerate(beliefs, start=1):
            progress.set_postfix(
                _format_turn_progress(case_id, row.get("stage"), turn_id, belief_idx, len(beliefs)),
                refresh=False,
            )
            total_beliefs += 1
            btext = belief.get("text", "") or ""
            candidates = _resolve_candidate_evidences(
                belief=belief,
                evidence_bank=evidence_bank,
                ev_map=ev_map,
                candidate_top_k=candidate_top_k,
            )
            candidate_ids = [ev["evidence_id"] for ev in candidates]
            belief["candidate_evidence_ids"] = candidate_ids

            prompt = build_verify_belief_prompt(
                case_id=case_id,
                stage=row.get("stage"),
                belief_text=btext,
                candidate_evidences=candidates,
                support_tau=support_tau,
                partial_tau=partial_tau,
            )
            obj, meta = generate_json(
                prompt=prompt,
                schema_name="BeliefSupportVerdict",
                model_cfg=llm_cfg,
                system_prompt=VERIFY_SYSTEM_PROMPT,
                max_retries_override=max_retries,
            )
            row_retry += int(meta.get("retry_count") or 0)
            row_repair = row_repair or bool(meta.get("json_repair_applied"))

            if obj is None:
                label = "unsupported"
                score = 0.0
                verified_ids = []
                row_error = meta.get("error_type") or "verify_json_failed"
                error_type_counts[row_error] += 1
            else:
                raw_label = str(obj.get("label", "")).strip().lower()
                raw_score = obj.get("score", 0.0)
                try:
                    score = float(raw_score)
                except Exception:
                    score = 0.0
                score = max(0.0, min(1.0, score))
                label = raw_label if raw_label in {"supported", "partial", "unsupported"} else _label_from_score(
                    score, support_tau=support_tau, partial_tau=partial_tau
                )

                raw_ids = obj.get("best_evidence_ids") or []
                verified_ids = [eid for eid in raw_ids if isinstance(eid, str) and eid in ev_map]
                if not verified_ids and label != "unsupported":
                    verified_ids = candidate_ids[:1]
            if not verified_ids and link_policy == "trace" and candidate_ids:
                verified_ids = candidate_ids[:1]

            if label == "supported":
                supported += 1
            elif label == "partial":
                partial += 1
            else:
                unsupported += 1

            belief["belief_support"] = label
            belief["verified_evidence_ids"] = verified_ids
            belief["verification_score"] = round(score, 6)

            if verified_ids:
                verified_ids_union.update(verified_ids)
            labels.append(label)
            scores.append(score)

        retry_total += row_retry
        if row_repair:
            json_repair_total += 1

        if not beliefs:
            turn_belief_support = None
            turn_score = None
        else:
            c_supported = labels.count("supported")
            c_partial = labels.count("partial")
            c_unsupported = labels.count("unsupported")
            if c_supported >= max(c_partial, c_unsupported):
                turn_belief_support = "supported"
            elif c_partial >= c_unsupported:
                turn_belief_support = "partial"
            else:
                turn_belief_support = "unsupported"
            turn_score = round(sum(scores) / len(scores), 6)

        out = dict(row)
        out.update(
            {
                "beliefs": beliefs,
                "belief_support": turn_belief_support,
                "verified_evidence_ids": sorted(verified_ids_union),
                "verification_score": turn_score,
                "support_tau": support_tau,
                "partial_tau": partial_tau,
                "verify_method": "llm_v1",
                "api_model": llm_cfg.model,
                "api_provider": llm_cfg.provider,
                "retry_count": row_retry,
                "json_repair_applied": row_repair,
                "error_type": row_error,
                "link_policy": link_policy,
            }
        )
        out_rows.append(out)

    write_jsonl(output_path, out_rows)
    summary = {
        "extracted_path": extracted_path,
        "case_jsonl_path": case_jsonl_path,
        "output_path": output_path,
        "turns_total": len(out_rows),
        "beliefs_total": total_beliefs,
        "beliefs_supported": supported,
        "beliefs_partial": partial,
        "beliefs_unsupported": unsupported,
        "supported_rate": (supported / total_beliefs) if total_beliefs else 0.0,
        "partial_rate": (partial / total_beliefs) if total_beliefs else 0.0,
        "unsupported_rate": (unsupported / total_beliefs) if total_beliefs else 0.0,
        "verify_method": "llm_v1",
        "api_model": llm_cfg.model,
        "api_provider": llm_cfg.provider,
        "retry_total": retry_total,
        "retry_avg_per_turn": (retry_total / len(out_rows)) if out_rows else 0.0,
        "json_repair_rate": (json_repair_total / len(out_rows)) if out_rows else 0.0,
        "error_type_counts": dict(error_type_counts),
        "pilot_case_count": len(selected_case_ids) if selected_case_ids else None,
        "link_policy": link_policy,
    }
    return summary
