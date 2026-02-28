"""Ground and verify extracted beliefs against evidence bank."""

from typing import Dict, List, Tuple

from .io_utils import iter_jsonl, write_jsonl
from .text_utils import lexical_overlap_score


def _build_case_index(case_jsonl_path: str) -> Dict[Tuple[str, str], Dict]:
    idx: Dict[Tuple[str, str], Dict] = {}
    for row in iter_jsonl(case_jsonl_path):
        idx[(str(row.get("case_id")), row.get("stage"))] = row
    return idx


def _retrieve_top_evidence_ids(text: str, evidence_bank: List[Dict], top_k: int = 3) -> List[str]:
    scored = []
    for ev in evidence_bank:
        score = lexical_overlap_score(text, ev.get("sentence_text", ""))
        if score > 0:
            scored.append((ev["evidence_id"], score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [eid for eid, _ in scored[:top_k]]


def _support_label(score: float, support_tau: float, partial_tau: float) -> str:
    if score >= support_tau:
        return "supported"
    if score >= partial_tau:
        return "partial"
    return "unsupported"


def verify_grounding(
    extracted_path: str,
    case_jsonl_path: str,
    output_path: str,
    support_tau: float = 0.70,
    partial_tau: float = 0.40,
) -> Dict:
    case_idx = _build_case_index(case_jsonl_path)
    out_rows: List[Dict] = []

    total_beliefs = 0
    supported = 0
    partial = 0
    unsupported = 0

    for row in iter_jsonl(extracted_path):
        key = (str(row.get("case_id")), row.get("stage"))
        case = case_idx.get(key, {})
        evidence_bank = case.get("evidence_bank", [])
        ev_map = {ev["evidence_id"]: ev for ev in evidence_bank}

        beliefs = row.get("beliefs", []) or []
        verified_ids_union = set()
        scores = []
        labels = []

        for belief in beliefs:
            total_beliefs += 1
            btext = belief.get("text", "")
            candidate_ids = belief.get("candidate_evidence_ids") or []
            if not candidate_ids:
                candidate_ids = _retrieve_top_evidence_ids(btext, evidence_bank, top_k=3)
                belief["candidate_evidence_ids"] = candidate_ids

            best_score = 0.0
            best_id = None
            for eid in candidate_ids:
                ev = ev_map.get(eid)
                if not ev:
                    continue
                score = lexical_overlap_score(btext, ev.get("sentence_text", ""))
                if score > best_score:
                    best_score = score
                    best_id = eid

            label = _support_label(best_score, support_tau=support_tau, partial_tau=partial_tau)
            if label == "supported":
                supported += 1
            elif label == "partial":
                partial += 1
            else:
                unsupported += 1

            verified_ids = []
            if best_id is not None and best_score >= partial_tau:
                verified_ids = [best_id]
                verified_ids_union.add(best_id)

            belief["belief_support"] = label
            belief["verified_evidence_ids"] = verified_ids
            belief["verification_score"] = round(best_score, 6)

            labels.append(label)
            scores.append(best_score)

        if not beliefs:
            turn_belief_support = None
            turn_score = None
        else:
            # priority tie-break: supported > partial > unsupported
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
                "verify_method": "lexical_v1",
                "retry_count": 0,
                "json_repair_applied": False,
                "error_type": None,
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
    }
    return summary
