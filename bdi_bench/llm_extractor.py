"""LLM-based sidecar extractor for BDI fields."""

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from tqdm import tqdm

from .constants import INTENTION_LABELS, OTHER_INTENTION_LABEL
from .io_utils import iter_jsonl, write_jsonl
from .llm_client import LLMConfig, generate_json
from .llm_task_pool import PoolTask, resolve_key_tags, run_task_pool
from .prompt_templates import EXTRACT_SYSTEM_PROMPT, build_extract_turn_prompt
from .text_utils import hybrid_overlap_score, make_concept_id


_META_BELIEF_PATTERNS = [
    re.compile(r"\b(consensus|agree|agreement|disagree|terminate|continue discussion|panel|specialists?)\b", re.IGNORECASE),
    re.compile(r"\b(final directive|final statement|medical supervisor)\b", re.IGNORECASE),
    re.compile(r"```|\"Most Likely Diagnosis\"|\"Differential Diagnosis\"", re.IGNORECASE),
    re.compile(r"\b(priority|prioritization|sequence|workflow|coordination|workup plan|management plan)\b", re.IGNORECASE),
    re.compile(r"\b(we need to|must discuss|areas of disagreement|not terminated|consensus summary)\b", re.IGNORECASE),
]


def _build_case_index(case_jsonl_path: str) -> Dict[Tuple[str, str], Dict]:
    idx: Dict[Tuple[str, str], Dict] = {}
    for row in iter_jsonl(case_jsonl_path):
        idx[(str(row.get("case_id")), row.get("stage"))] = row
    return idx


def _chunk_text(text: str, chunk_chars: int) -> List[str]:
    if not text:
        return [""]
    if len(text) <= chunk_chars:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_chars)
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + int(chunk_chars * 0.5):
                end = space
        chunks.append(text[start:end].strip())
        start = end
    return [c for c in chunks if c]


def _is_meta_belief(text: str) -> bool:
    txt = (text or "").strip()
    if not txt:
        return True
    if len(txt) > 420:
        return True
    return any(p.search(txt) for p in _META_BELIEF_PATTERNS)


def _normalize_intention(label: Optional[str]) -> str:
    if not label:
        return OTHER_INTENTION_LABEL
    label = label.strip()
    return label if label in INTENTION_LABELS else OTHER_INTENTION_LABEL


def _atomize_belief_text(text: str) -> List[str]:
    base = (text or "").strip()
    if not base:
        return []
    # Split long compound beliefs to reduce unsupported long-tail under strict verification.
    pieces = re.split(r"\s+(?:and|or|but|while)\s+|;\s*|:\s*", base, flags=re.IGNORECASE)
    out: List[str] = []
    for part in pieces:
        norm = part.strip()
        if len(norm) < 15:
            continue
        out.append(norm)
    if not out:
        return [base]
    return out


def _retrieve_candidate_evidence_ids(sentence: str, evidence_bank: List[Dict], top_k: int = 5) -> List[str]:
    scored: List[Tuple[str, float]] = []
    for ev in evidence_bank:
        score = hybrid_overlap_score(sentence, ev.get("sentence_text", ""), ev.get("section"))
        if score > 0:
            scored.append((ev["evidence_id"], score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [eid for eid, _ in scored[:top_k]]


def _retrieve_evidence_context(content_chunk: str, evidence_bank: List[Dict], top_k: int = 10) -> List[Dict[str, str]]:
    scored: List[Tuple[Dict, float]] = []
    for ev in evidence_bank:
        score = hybrid_overlap_score(content_chunk, ev.get("sentence_text", ""), ev.get("section"))
        if score > 0:
            scored.append((ev, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    picked = [ev for ev, _ in scored[:top_k]]
    if not picked:
        picked = evidence_bank[:top_k]
    out: List[Dict[str, str]] = []
    for ev in picked:
        out.append({"evidence_id": str(ev.get("evidence_id")), "sentence_text": str(ev.get("sentence_text", ""))})
    return out


def _max_evidence_overlap(text: str, evidence_bank: List[Dict]) -> float:
    best = 0.0
    for ev in evidence_bank:
        score = hybrid_overlap_score(text, str(ev.get("sentence_text", "")), ev.get("section"))
        if score > best:
            best = score
    return best


def _normalize_candidate_ids(raw_ids: List, valid_ids: Set[str], limit: int = 2) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for eid in raw_ids:
        if not isinstance(eid, str):
            continue
        if eid not in valid_ids:
            continue
        if eid in seen:
            continue
        out.append(eid)
        seen.add(eid)
        if len(out) >= limit:
            break
    return out


def _merge_chunk_outputs(
    outputs: List[Dict],
    run_id: str,
    turn_id: int,
    evidence_bank: List[Dict],
    max_beliefs_per_turn: int = 6,
    belief_min_overlap: float = 0.0,
    filter_meta_beliefs: bool = True,
) -> Tuple[List[Dict], List[Dict], List[Dict], float, Dict]:
    beliefs: List[Dict] = []
    desires: List[Dict] = []
    intentions: List[Dict] = []
    confidence_parts: List[float] = []

    best_belief_by_concept: Dict[str, Dict] = {}
    desire_seen: Set[str] = set()
    intention_seen: Set[Tuple[str, str]] = set()

    desire_idx = 0
    raw_belief_count = 0
    drop_reasons = Counter()

    valid_evidence_ids = {str(ev.get("evidence_id")) for ev in evidence_bank}
    candidate_beliefs: List[Dict] = []

    for chunk_obj in outputs:
        confidence_parts.append(float(chunk_obj.get("extract_confidence") or 0.0))

        for b in chunk_obj.get("beliefs", []) or []:
            base_text = (b.get("text") or "").strip()
            if not base_text:
                continue
            for text in _atomize_belief_text(base_text):
                raw_belief_count += 1
                concept_id = make_concept_id(text)

                candidate_ids = _normalize_candidate_ids(b.get("candidate_evidence_ids") or [], valid_evidence_ids, limit=2)
                if not candidate_ids:
                    candidate_ids = _normalize_candidate_ids(
                        _retrieve_candidate_evidence_ids(text, evidence_bank, top_k=2),
                        valid_evidence_ids,
                        limit=2,
                    )
                if not candidate_ids:
                    drop_reasons["no_evidence_id"] += 1
                    continue

                if filter_meta_beliefs and _is_meta_belief(text):
                    drop_reasons["meta_belief"] += 1
                    continue

                overlap = _max_evidence_overlap(text, evidence_bank)
                if overlap < belief_min_overlap:
                    drop_reasons["low_overlap"] += 1
                    continue

                candidate = {
                    "text": text,
                    "concept_id": concept_id,
                    "polarity": "deny" if (b.get("polarity") == "deny") else "affirm",
                    "certainty": float(b.get("certainty") or 0.6),
                    "candidate_evidence_ids": candidate_ids,
                    "overlap": overlap,
                }
                prev = best_belief_by_concept.get(concept_id)
                if prev is None or (candidate["overlap"], candidate["certainty"]) > (
                    prev["overlap"],
                    prev["certainty"],
                ):
                    best_belief_by_concept[concept_id] = candidate

        for d in chunk_obj.get("desires", []) or []:
            text = (d.get("text") or "").strip()
            if not text:
                continue
            key = text.lower()
            if key in desire_seen:
                continue
            desire_seen.add(key)
            desires.append(
                {
                    "desire_id": "{}:t{}:d{}".format(run_id, turn_id, desire_idx),
                    "text": text,
                    "desire_type": d.get("desire_type") or "other",
                    "priority": d.get("priority") or "medium",
                    "status": d.get("status") or "proposed",
                }
            )
            desire_idx += 1

        for it in chunk_obj.get("intentions", []) or []:
            label = _normalize_intention(it.get("intention_label"))
            action_span = (it.get("action_span") or "").strip()
            key = (label, action_span[:80])
            if key in intention_seen:
                continue
            intention_seen.add(key)
            intentions.append(
                {
                    "intention_label": label,
                    "target_goal": it.get("target_goal"),
                    "action_span": action_span if action_span else None,
                    "rationale_short": it.get("rationale_short"),
                }
            )

    candidate_beliefs = list(best_belief_by_concept.values())
    candidate_beliefs.sort(key=lambda x: (x["overlap"], x["certainty"]), reverse=True)
    if len(candidate_beliefs) > max_beliefs_per_turn:
        drop_reasons["low_overlap"] += (len(candidate_beliefs) - max_beliefs_per_turn)
        candidate_beliefs = candidate_beliefs[:max_beliefs_per_turn]

    for belief_idx, b in enumerate(candidate_beliefs):
        beliefs.append(
            {
                "belief_id": "{}:t{}:b{}".format(run_id, turn_id, belief_idx),
                "text": b["text"],
                "concept_id": b["concept_id"],
                "polarity": b["polarity"],
                "certainty": b["certainty"],
                "candidate_evidence_ids": b["candidate_evidence_ids"],
            }
        )

    extract_conf = sum(confidence_parts) / len(confidence_parts) if confidence_parts else 0.0
    kept_belief_count = len(beliefs)
    belief_stats = {
        "belief_count_raw": raw_belief_count,
        "belief_count_kept": kept_belief_count,
        "belief_drop_rate": ((raw_belief_count - kept_belief_count) / raw_belief_count) if raw_belief_count else 0.0,
        "belief_drop_reason_counts": dict(drop_reasons),
    }

    return beliefs, desires, intentions, max(0.0, min(1.0, extract_conf)), belief_stats


def _select_pilot_case_ids(raw_traces_path: str, max_cases: int) -> Set[str]:
    if max_cases <= 0:
        return set()
    lengths_by_case: Dict[str, List[int]] = defaultdict(list)
    for row in iter_jsonl(raw_traces_path):
        case_id = str(row.get("case_id"))
        content = row.get("content") or ""
        lengths_by_case[case_id].append(len(content))
    stats = [(cid, sum(v) / len(v)) for cid, v in lengths_by_case.items() if v]
    if not stats:
        return set()
    stats.sort(key=lambda x: x[1])
    if len(stats) <= max_cases:
        return {cid for cid, _ in stats}

    bins = 3
    picked: List[str] = []
    per_bin = max(1, max_cases // bins)
    for b in range(bins):
        start = int(len(stats) * b / bins)
        end = int(len(stats) * (b + 1) / bins)
        sub = stats[start:end]
        if not sub:
            continue
        step = max(1, len(sub) // per_bin)
        for i in range(0, len(sub), step):
            picked.append(sub[i][0])
            if len(picked) >= max_cases:
                return set(picked[:max_cases])
    return set(picked[:max_cases])


def _format_turn_progress(case_id: str, stage: object, turn_id: object) -> Dict[str, str]:
    return {
        "case": case_id,
        "stage": str(stage or ""),
        "turn": str(turn_id),
    }


def extract_turn_bdi_llm(
    raw_traces_path: str,
    case_jsonl_path: str,
    output_path: str,
    llm_cfg: LLMConfig,
    chunk_chars: int = 3500,
    max_retries: int = 3,
    max_cases: int = 0,
    evidence_context_top_k: int = 10,
    max_beliefs_per_turn: int = 6,
    belief_min_overlap: float = 0.0,
    filter_meta_beliefs: bool = True,
) -> Dict:
    case_idx = _build_case_index(case_jsonl_path)
    out_rows: List[Dict] = []
    success = 0
    errors = 0
    other_intentions = 0
    retry_total = 0
    json_repair_count = 0
    error_type_counts: Dict[str, int] = defaultdict(int)

    belief_raw_total = 0
    belief_kept_total = 0
    belief_drop_reason_counts = Counter()

    selected_case_ids = _select_pilot_case_ids(raw_traces_path, max_cases) if max_cases > 0 else set()

    source_rows: List[Dict] = []
    for row in iter_jsonl(raw_traces_path):
        case_id = str(row.get("case_id"))
        if selected_case_ids and case_id not in selected_case_ids:
            continue
        source_rows.append(row)

    progress = tqdm(source_rows, desc="LLM Extract", unit="turn")
    for row in progress:
        case_id = str(row.get("case_id"))
        key = (case_id, row.get("stage"))
        case = case_idx.get(key, {})
        input_sections = case.get("input_sections", {})
        evidence_bank = case.get("evidence_bank", [])
        content = row.get("content", "") or ""
        run_id = row.get("run_id", "unknown_run")
        turn_id = int(row.get("turn_id", 0))
        progress.set_postfix(_format_turn_progress(case_id, row.get("stage"), turn_id), refresh=False)

        chunks = _chunk_text(content, chunk_chars=chunk_chars)
        chunk_results: List[Dict] = []
        row_retry = 0
        row_repair = False
        row_error = None

        for ci, chunk in enumerate(chunks, start=1):
            evidence_context = _retrieve_evidence_context(chunk, evidence_bank, top_k=evidence_context_top_k)
            prompt = build_extract_turn_prompt(
                case_id=case_id,
                stage=row.get("stage"),
                speaker_id=row.get("speaker_id"),
                speaker_role=row.get("speaker_role"),
                turn_id=turn_id,
                content_chunk=chunk,
                chunk_index=ci,
                chunk_total=len(chunks),
                input_sections=input_sections,
                candidate_evidences=evidence_context,
                max_beliefs_per_turn=max_beliefs_per_turn,
            )
            obj, meta = generate_json(
                prompt=prompt,
                schema_name="TurnBDIRecordChunk",
                model_cfg=llm_cfg,
                system_prompt=EXTRACT_SYSTEM_PROMPT,
                max_retries_override=max_retries,
            )
            row_retry += int(meta.get("retry_count") or 0)
            row_repair = row_repair or bool(meta.get("json_repair_applied"))
            if obj is None:
                row_error = meta.get("error_type") or "unknown_error"
                break
            chunk_results.append(obj)

        retry_total += row_retry
        if row_repair:
            json_repair_count += 1

        if row_error:
            errors += 1
            error_type_counts[row_error] += 1
            out = dict(row)
            out.update(
                {
                    "beliefs": [],
                    "desires": [],
                    "intentions": [],
                    "extract_confidence": 0.0,
                    "parser_status": "error",
                    "prompt_version": "bdi_extract_llm_v1",
                    "model_version": llm_cfg.model,
                    "extract_method": "llm_v1",
                    "api_model": llm_cfg.model,
                    "api_provider": llm_cfg.provider,
                    "retry_count": row_retry,
                    "json_repair_applied": row_repair,
                    "error_type": row_error,
                    "belief_count_raw": 0,
                    "belief_count_kept": 0,
                    "belief_drop_rate": 0.0,
                    "belief_drop_reason_counts": {},
                }
            )
            out_rows.append(out)
            continue

        beliefs, desires, intentions, conf, belief_stats = _merge_chunk_outputs(
            chunk_results,
            run_id=run_id,
            turn_id=turn_id,
            evidence_bank=evidence_bank,
            max_beliefs_per_turn=max_beliefs_per_turn,
            belief_min_overlap=belief_min_overlap,
            filter_meta_beliefs=filter_meta_beliefs,
        )

        belief_raw_total += int(belief_stats.get("belief_count_raw", 0))
        belief_kept_total += int(belief_stats.get("belief_count_kept", 0))
        belief_drop_reason_counts.update(belief_stats.get("belief_drop_reason_counts", {}))

        if not intentions:
            intentions = [
                {
                    "intention_label": OTHER_INTENTION_LABEL,
                    "target_goal": None,
                    "action_span": None,
                    "rationale_short": "no_intention_from_llm",
                }
            ]
        for it in intentions:
            if it.get("intention_label") == OTHER_INTENTION_LABEL:
                other_intentions += 1

        out = dict(row)
        out.update(
            {
                "beliefs": beliefs,
                "desires": desires,
                "intentions": intentions,
                "extract_confidence": conf,
                "parser_status": "success",
                "prompt_version": "bdi_extract_llm_v1",
                "model_version": llm_cfg.model,
                "extract_method": "llm_v1",
                "api_model": llm_cfg.model,
                "api_provider": llm_cfg.provider,
                "retry_count": row_retry,
                "json_repair_applied": row_repair,
                "error_type": None,
                "belief_count_raw": belief_stats["belief_count_raw"],
                "belief_count_kept": belief_stats["belief_count_kept"],
                "belief_drop_rate": belief_stats["belief_drop_rate"],
                "belief_drop_reason_counts": belief_stats["belief_drop_reason_counts"],
            }
        )
        out_rows.append(out)
        success += 1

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
        "extract_method": "llm_v1",
        "api_model": llm_cfg.model,
        "api_provider": llm_cfg.provider,
        "retry_total": retry_total,
        "retry_avg_per_turn": (retry_total / len(out_rows)) if out_rows else 0.0,
        "json_repair_rate": (json_repair_count / len(out_rows)) if out_rows else 0.0,
        "error_type_counts": dict(error_type_counts),
        "pilot_case_count": len(selected_case_ids) if selected_case_ids else None,
        "evidence_context_top_k": evidence_context_top_k,
        "max_beliefs_per_turn": max_beliefs_per_turn,
        "belief_min_overlap": belief_min_overlap,
        "filter_meta_beliefs": filter_meta_beliefs,
        "belief_count_raw_total": belief_raw_total,
        "belief_count_kept_total": belief_kept_total,
        "belief_drop_rate": ((belief_raw_total - belief_kept_total) / belief_raw_total) if belief_raw_total else 0.0,
        "belief_drop_reason_counts": dict(belief_drop_reason_counts),
    }
    return summary


def _llm_error_row(
    row: Dict,
    llm_cfg: LLMConfig,
    row_retry: int,
    row_repair: bool,
    row_error: str,
) -> Dict:
    out = dict(row)
    out.update(
        {
            "beliefs": [],
            "desires": [],
            "intentions": [],
            "extract_confidence": 0.0,
            "parser_status": "error",
            "prompt_version": "bdi_extract_llm_v1",
            "model_version": llm_cfg.model,
            "extract_method": "llm_v1",
            "api_model": llm_cfg.model,
            "api_provider": llm_cfg.provider,
            "retry_count": row_retry,
            "json_repair_applied": row_repair,
            "error_type": row_error,
            "belief_count_raw": 0,
            "belief_count_kept": 0,
            "belief_drop_rate": 0.0,
            "belief_drop_reason_counts": {},
        }
    )
    return out


def _llm_success_row(
    row: Dict,
    llm_cfg: LLMConfig,
    chunk_results: List[Dict],
    row_retry: int,
    row_repair: bool,
    evidence_bank: List[Dict],
    max_beliefs_per_turn: int,
    belief_min_overlap: float,
    filter_meta_beliefs: bool,
) -> Tuple[Dict, Dict, int]:
    run_id = row.get("run_id", "unknown_run")
    turn_id = int(row.get("turn_id", 0))
    beliefs, desires, intentions, conf, belief_stats = _merge_chunk_outputs(
        chunk_results,
        run_id=run_id,
        turn_id=turn_id,
        evidence_bank=evidence_bank,
        max_beliefs_per_turn=max_beliefs_per_turn,
        belief_min_overlap=belief_min_overlap,
        filter_meta_beliefs=filter_meta_beliefs,
    )
    other_intentions = 0
    if not intentions:
        intentions = [
            {
                "intention_label": OTHER_INTENTION_LABEL,
                "target_goal": None,
                "action_span": None,
                "rationale_short": "no_intention_from_llm",
            }
        ]
    for it in intentions:
        if it.get("intention_label") == OTHER_INTENTION_LABEL:
            other_intentions += 1

    out = dict(row)
    out.update(
        {
            "beliefs": beliefs,
            "desires": desires,
            "intentions": intentions,
            "extract_confidence": conf,
            "parser_status": "success",
            "prompt_version": "bdi_extract_llm_v1",
            "model_version": llm_cfg.model,
            "extract_method": "llm_v1",
            "api_model": llm_cfg.model,
            "api_provider": llm_cfg.provider,
            "retry_count": row_retry,
            "json_repair_applied": row_repair,
            "error_type": None,
            "belief_count_raw": belief_stats["belief_count_raw"],
            "belief_count_kept": belief_stats["belief_count_kept"],
            "belief_drop_rate": belief_stats["belief_drop_rate"],
            "belief_drop_reason_counts": belief_stats["belief_drop_reason_counts"],
        }
    )
    return out, belief_stats, other_intentions


def extract_turn_bdi_llm_pooled(
    raw_traces_path: str,
    case_jsonl_path: str,
    output_path: str,
    config_list_path: str,
    key_tags: Optional[Sequence[str]] = None,
    key_file_path: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    chunk_chars: int = 3500,
    task_max_attempts: int = 5,
    retry_cooldown_initial: float = 10.0,
    retry_cooldown_max: float = 60.0,
    request_interval_sec: float = 0.5,
    progress_interval: float = 10.0,
    max_cases: int = 0,
    evidence_context_top_k: int = 10,
    max_beliefs_per_turn: int = 6,
    belief_min_overlap: float = 0.0,
    filter_meta_beliefs: bool = True,
    temperature: float = 0.0,
    max_output_tokens: int = 2000,
    log_path: Optional[str] = None,
    emit_progress: bool = True,
) -> Dict:
    tags = resolve_key_tags(key_tags=key_tags, key_file_path=key_file_path)
    representative_cfg = None
    case_idx = _build_case_index(case_jsonl_path)
    selected_case_ids = _select_pilot_case_ids(raw_traces_path, max_cases) if max_cases > 0 else set()

    source_rows: List[Dict] = []
    tasks: List[PoolTask] = []
    task_payload_by_id: Dict[str, Dict[str, Any]] = {}
    row_contexts: Dict[int, Dict[str, Any]] = {}
    for original_index, row in enumerate(iter_jsonl(raw_traces_path)):
        case_id = str(row.get("case_id"))
        if selected_case_ids and case_id not in selected_case_ids:
            continue
        row_index = len(source_rows)
        source_rows.append(row)
        key = (case_id, row.get("stage"))
        case = case_idx.get(key, {})
        input_sections = case.get("input_sections", {})
        evidence_bank = case.get("evidence_bank", [])
        content = row.get("content", "") or ""
        turn_id = int(row.get("turn_id", 0))
        chunks = _chunk_text(content, chunk_chars=chunk_chars)
        row_contexts[row_index] = {
            "row": row,
            "evidence_bank": evidence_bank,
            "task_ids": [],
        }
        for ci, chunk in enumerate(chunks, start=1):
            evidence_context = _retrieve_evidence_context(chunk, evidence_bank, top_k=evidence_context_top_k)
            prompt = build_extract_turn_prompt(
                case_id=case_id,
                stage=row.get("stage"),
                speaker_id=row.get("speaker_id"),
                speaker_role=row.get("speaker_role"),
                turn_id=turn_id,
                content_chunk=chunk,
                chunk_index=ci,
                chunk_total=len(chunks),
                input_sections=input_sections,
                candidate_evidences=evidence_context,
                max_beliefs_per_turn=max_beliefs_per_turn,
            )
            task_id = "{}|{}|{}|{}|{}".format(
                row_index,
                case_id,
                row.get("stage") or "",
                turn_id,
                ci,
            )
            row_contexts[row_index]["task_ids"].append(task_id)
            payload = {
                "prompt": prompt,
                "row_index": row_index,
                "chunk_index": ci,
            }
            task_payload_by_id[task_id] = payload
            tasks.append(PoolTask(task_id=task_id, payload=payload))

    if checkpoint_path is None:
        checkpoint_path = str(output_path) + ".pool_checkpoint.jsonl"

    def worker(task: PoolTask, model_cfg: LLMConfig, key_tag: str, attempt: int):
        nonlocal representative_cfg
        if representative_cfg is None:
            representative_cfg = model_cfg
        obj, meta = generate_json(
            prompt=task.payload["prompt"],
            schema_name="TurnBDIRecordChunk",
            model_cfg=model_cfg,
            system_prompt=EXTRACT_SYSTEM_PROMPT,
            max_retries_override=0,
        )
        if obj is None:
            return None, meta
        return obj, meta

    pool_summary = run_task_pool(
        tasks=tasks,
        checkpoint_path=checkpoint_path,
        key_tags=tags,
        config_list_path=config_list_path,
        worker_func=worker,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        request_interval_sec=request_interval_sec,
        task_max_attempts=task_max_attempts,
        retry_cooldown_initial=retry_cooldown_initial,
        retry_cooldown_max=retry_cooldown_max,
        progress_interval=progress_interval,
        emit_progress=emit_progress,
        log_path=log_path,
    )
    if representative_cfg is None:
        from .llm_client import load_llm_config_by_tag

        representative_cfg = load_llm_config_by_tag(
            tag=tags[0],
            config_list_path=config_list_path,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            max_retries=0,
            request_interval_sec=0.0,
        )

    out_rows: List[Dict] = []
    success = 0
    errors = 0
    other_intentions = 0
    retry_total = 0
    json_repair_count = 0
    error_type_counts: Dict[str, int] = defaultdict(int)
    belief_raw_total = 0
    belief_kept_total = 0
    belief_drop_reason_counts = Counter()

    for row_index in range(len(source_rows)):
        ctx = row_contexts[row_index]
        row = ctx["row"]
        chunk_results: List[Tuple[int, Dict]] = []
        row_retry = 0
        row_repair = False
        row_error = None
        for task_id in ctx["task_ids"]:
            record = pool_summary.final_results.get(task_id)
            if not record or record.get("status") != "completed":
                row_error = (record or {}).get("error_type") or "pool_task_missing"
                row_retry += int((record or {}).get("attempts") or 0)
                break
            row_retry += max(0, int(record.get("attempts") or 1) - 1)
            meta = record.get("meta") or {}
            row_repair = row_repair or bool(meta.get("json_repair_applied"))
            chunk_index = int(task_payload_by_id.get(task_id, {}).get("chunk_index") or 0)
            chunk_results.append((chunk_index, record.get("result") or {}))

        retry_total += row_retry
        if row_repair:
            json_repair_count += 1

        if row_error:
            errors += 1
            error_type_counts[str(row_error)] += 1
            out_rows.append(_llm_error_row(row, representative_cfg, row_retry, row_repair, str(row_error)))
            continue

        chunk_results.sort(key=lambda item: item[0])
        out, belief_stats, row_other_intentions = _llm_success_row(
            row=row,
            llm_cfg=representative_cfg,
            chunk_results=[item[1] for item in chunk_results],
            row_retry=row_retry,
            row_repair=row_repair,
            evidence_bank=ctx["evidence_bank"],
            max_beliefs_per_turn=max_beliefs_per_turn,
            belief_min_overlap=belief_min_overlap,
            filter_meta_beliefs=filter_meta_beliefs,
        )
        belief_raw_total += int(belief_stats.get("belief_count_raw", 0))
        belief_kept_total += int(belief_stats.get("belief_count_kept", 0))
        belief_drop_reason_counts.update(belief_stats.get("belief_drop_reason_counts", {}))
        other_intentions += row_other_intentions
        out_rows.append(out)
        success += 1

    write_jsonl(output_path, out_rows)
    return {
        "raw_traces_path": raw_traces_path,
        "case_jsonl_path": case_jsonl_path,
        "output_path": output_path,
        "checkpoint_path": checkpoint_path,
        "turns_total": len(out_rows),
        "turns_success": success,
        "turns_error": errors,
        "intention_other_count": other_intentions,
        "intention_other_rate": (other_intentions / len(out_rows)) if out_rows else 0.0,
        "extract_method": "llm_v1_pool",
        "api_model": representative_cfg.model,
        "api_provider": representative_cfg.provider,
        "worker_count": pool_summary.worker_count,
        "pool_completed": pool_summary.completed,
        "pool_failed": pool_summary.failed,
        "pool_cooldown_retries": pool_summary.cooldown_retries,
        "pool_retry_attempts_total": pool_summary.retry_attempts_total,
        "pool_resumed_final_tasks": pool_summary.resumed_final_tasks,
        "retry_total": retry_total,
        "retry_avg_per_turn": (retry_total / len(out_rows)) if out_rows else 0.0,
        "json_repair_rate": (json_repair_count / len(out_rows)) if out_rows else 0.0,
        "error_type_counts": dict(error_type_counts),
        "pilot_case_count": len(selected_case_ids) if selected_case_ids else None,
        "evidence_context_top_k": evidence_context_top_k,
        "max_beliefs_per_turn": max_beliefs_per_turn,
        "belief_min_overlap": belief_min_overlap,
        "filter_meta_beliefs": filter_meta_beliefs,
        "belief_count_raw_total": belief_raw_total,
        "belief_count_kept_total": belief_kept_total,
        "belief_drop_rate": ((belief_raw_total - belief_kept_total) / belief_raw_total) if belief_raw_total else 0.0,
        "belief_drop_reason_counts": dict(belief_drop_reason_counts),
    }
