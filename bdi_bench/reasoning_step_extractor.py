"""Reasoning-step extraction from long agent turns for benchmark v2."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tqdm import tqdm

from .agent_turns import agent_dialogue_turns
from .constants import DESIRE_TYPES, INTENTION_LABELS, OTHER_INTENTION_LABEL
from .io_utils import iter_jsonl, write_jsonl
from .llm_client import LLMConfig, generate_json, load_llm_config_by_tag
from .prompt_templates import (
    EXTRACT_SYSTEM_PROMPT,
    build_extract_reasoning_steps_prompt,
)

IMPLICIT_COLLABORATION_EVENT_TYPES = {
    "proposal",
    "challenge",
    "critique",
    "agreement",
    "synthesis",
    "handoff",
    "consensus",
    "disagreement",
    "question",
    "test_prioritization",
    "other",
}

LONG_TURN_CHUNK_CHAR_LIMIT = 3000


def _normalize_desire_type(value: str) -> str:
    value = str(value or "").strip().lower()
    return value if value in DESIRE_TYPES else "other"


def _normalize_intention_label(value: str) -> str:
    value = str(value or "").strip()
    return value if value in INTENTION_LABELS else OTHER_INTENTION_LABEL


def _dedupe_strings(values: Sequence[Any]) -> List[str]:
    out: List[str] = []
    for item in values or []:
        text = str(item).strip()
        if text and text not in out:
            out.append(text)
    return out


def _chunk_turn_content(content: str, char_limit: Optional[int] = None) -> List[str]:
    if char_limit is None:
        char_limit = LONG_TURN_CHUNK_CHAR_LIMIT
    text = str(content or "")
    if len(text) <= char_limit:
        return [text]

    paragraphs = text.split("\n\n")
    chunks: List[str] = []
    current = ""
    for paragraph in paragraphs:
        piece = paragraph.strip()
        if not piece:
            continue
        if len(piece) > char_limit:
            if current:
                chunks.append(current)
                current = ""
            for start in range(0, len(piece), char_limit):
                chunks.append(piece[start : start + char_limit])
            continue
        candidate = piece if not current else "{}\n\n{}".format(current, piece)
        if len(candidate) <= char_limit:
            current = candidate
        else:
            chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks or [text]


def _normalize_implicit_collaboration_event(
    event: Dict[str, Any],
    trace_id: str,
    turn_id: int,
    event_idx: int,
    sender_id: str,
    sender_role: str,
    chunk_index: int = 0,
    valid_cluster_ids: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, Any]]:
    actor_label = str(event.get("actor_label") or "").strip() or sender_id or "Unknown"
    content = str(event.get("content") or "").strip()
    if not content:
        return None

    event_type = str(event.get("event_type") or "other").strip().lower()
    if event_type not in IMPLICIT_COLLABORATION_EVENT_TYPES:
        event_type = "other"

    target_cluster_ids = _dedupe_strings(event.get("target_cluster_ids") or [])
    if valid_cluster_ids is not None:
        valid_set = {str(cluster_id) for cluster_id in valid_cluster_ids}
        target_cluster_ids = [cluster_id for cluster_id in target_cluster_ids if cluster_id in valid_set]

    actor_role = str(event.get("actor_role") or "").strip().lower()
    if not actor_role:
        actor_role = sender_role or "unknown"

    return {
        "event_id": "{}:t{}:e{}".format(trace_id, turn_id, event_idx),
        "turn_id": turn_id,
        "event_index": event_idx,
        "chunk_index": chunk_index,
        "source_sender_id": sender_id,
        "source_sender_role": sender_role,
        "actor_label": actor_label,
        "actor_role": actor_role,
        "event_type": event_type,
        "content": content,
        "target_cluster_ids": target_cluster_ids,
    }


def _normalize_step(
    step: Dict[str, Any],
    trace_id: str,
    turn_id: int,
    step_idx: int,
    sender_id: str,
    sender_role: str,
    chunk_index: int = 0,
    valid_cluster_ids: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, Any]]:
    step_text = str(step.get("step_text") or "").strip()
    if not step_text:
        return None

    desires = []
    for item in step.get("desires") or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        normalized_desire = {
            "text": text,
            "desire_type": _normalize_desire_type(item.get("desire_type")),
        }
        target_uncertainty = str(item.get("target_uncertainty") or "").strip()
        if target_uncertainty:
            normalized_desire["target_uncertainty"] = target_uncertainty
        target_cluster_ids = _dedupe_strings(item.get("target_cluster_ids") or [])
        if valid_cluster_ids is not None:
            valid_set = {str(cluster_id) for cluster_id in valid_cluster_ids}
            target_cluster_ids = [cluster_id for cluster_id in target_cluster_ids if cluster_id in valid_set]
        if target_cluster_ids:
            normalized_desire["target_cluster_ids"] = target_cluster_ids
        priority = str(item.get("priority") or "").strip().lower()
        if priority in {"high", "medium", "low"}:
            normalized_desire["priority"] = priority
        status = str(item.get("status") or "").strip().lower()
        if status in {"proposed", "active", "resolved"}:
            normalized_desire["status"] = status
        desires.append(normalized_desire)

    raw_intentions = step.get("intentions") or []
    intention_label = OTHER_INTENTION_LABEL
    if raw_intentions and isinstance(raw_intentions[0], dict):
        intention_label = _normalize_intention_label(raw_intentions[0].get("intention_label"))

    handled_cluster_ids = _dedupe_strings(step.get("handled_cluster_ids") or [])
    if valid_cluster_ids is not None:
        valid_set = {str(cluster_id) for cluster_id in valid_cluster_ids}
        handled_cluster_ids = [cluster_id for cluster_id in handled_cluster_ids if cluster_id in valid_set]

    return {
        "step_id": "{}:t{}:s{}".format(trace_id, turn_id, step_idx),
        "turn_id": turn_id,
        "step_index": step_idx,
        "chunk_index": chunk_index,
        "sender_id": sender_id,
        "sender_role": sender_role,
        "step_text": step_text,
        "desires": desires,
        "intention_label": intention_label,
        "handled_cluster_ids": handled_cluster_ids,
    }


def _extract_steps_from_turn(
    trace: Dict[str, Any],
    turn: Dict[str, Any],
    model_cfg: LLMConfig,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    trace_id = str(trace.get("trace_id") or "")
    turn_id = int(turn.get("turn_id") or 0)
    sender_id = str(turn.get("sender_id") or "")
    sender_role = str(turn.get("sender_role") or "")
    gt_evidence_clusters = trace.get("gt_evidence_clusters") or []
    valid_cluster_ids = [
        str(cluster.get("cluster_id") or "")
        for cluster in gt_evidence_clusters
        if str(cluster.get("cluster_id") or "").strip()
    ]

    steps: List[Dict[str, Any]] = []
    implicit_events: List[Dict[str, Any]] = []
    metas: List[Dict[str, Any]] = []
    content_chunks = _chunk_turn_content(str(turn.get("content") or ""))
    for chunk_index, content_chunk in enumerate(content_chunks):
        prompt = build_extract_reasoning_steps_prompt(
            case_id=str(trace.get("case_id") or ""),
            stage=str(trace.get("stage") or "inital"),
            trace_id=trace_id,
            turn_id=turn_id,
            sender_id=sender_id,
            sender_role=sender_role,
            content=content_chunk,
            gt_evidence_clusters=gt_evidence_clusters,
        )
        result, meta = generate_json(
            prompt=prompt,
            schema_name="agent_reasoning_step_extraction",
            model_cfg=model_cfg,
            system_prompt=EXTRACT_SYSTEM_PROMPT,
        )
        meta = dict(meta or {})
        meta["chunk_index"] = chunk_index
        meta["chunk_count"] = len(content_chunks)
        metas.append(meta)
        if result is None:
            continue

        for step in result.get("reasoning_steps") or []:
            if not isinstance(step, dict):
                continue
            normalized = _normalize_step(
                step,
                trace_id,
                turn_id,
                len(steps),
                sender_id,
                sender_role,
                chunk_index=chunk_index,
                valid_cluster_ids=valid_cluster_ids,
            )
            if normalized is not None:
                steps.append(normalized)

        for event in result.get("implicit_collaboration_events") or []:
            if not isinstance(event, dict):
                continue
            normalized_event = _normalize_implicit_collaboration_event(
                event,
                trace_id,
                turn_id,
                len(implicit_events),
                sender_id,
                sender_role,
                chunk_index=chunk_index,
                valid_cluster_ids=valid_cluster_ids,
            )
            if normalized_event is not None:
                implicit_events.append(normalized_event)

    if metas:
        combined_meta = {
            "error_type": None if any(not meta.get("error_type") for meta in metas) else metas[-1].get("error_type"),
            "chunks": metas,
            "chunk_count": len(content_chunks),
        }
    else:
        combined_meta = {"error_type": "no_chunks", "chunks": [], "chunk_count": 0}
    return steps, implicit_events, combined_meta


def extract_reasoning_steps_from_traces(
    agent_traces_path: str,
    output_path: str,
    config_list_path: str,
    model_tag: str,
    temperature: float = 0.0,
    max_output_tokens: int = 1600,
    max_output_tokens_cap: Optional[int] = None,
    request_interval_sec: float = 0.0,
    max_retries: int = 5,
    retry_cooldown_initial_sec: float = 30.0,
    retry_cooldown_max_sec: float = 300.0,
    limit: Optional[int] = None,
    gt_cluster_path: str = "",
) -> Dict[str, Any]:
    model_cfg = load_llm_config_by_tag(
        tag=model_tag,
        config_list_path=config_list_path,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        max_output_tokens_cap=max_output_tokens_cap,
        request_interval_sec=request_interval_sec,
        max_retries=max_retries,
        retry_cooldown_initial_sec=retry_cooldown_initial_sec,
        retry_cooldown_max_sec=retry_cooldown_max_sec,
    )

    traces = list(iter_jsonl(agent_traces_path))
    if gt_cluster_path:
        gt_map = {
            "{}|{}".format(row.get("case_id"), row.get("stage")): row.get("gt_evidence_clusters") or []
            for row in iter_jsonl(gt_cluster_path)
        }
        enriched_traces = []
        for trace in traces:
            row = dict(trace)
            key = "{}|{}".format(row.get("case_id"), row.get("stage"))
            row["gt_evidence_clusters"] = gt_map.get(key, [])
            enriched_traces.append(row)
        traces = enriched_traces
    if limit:
        traces = traces[:limit]

    out_rows: List[Dict[str, Any]] = []
    failed_turns = 0
    total_steps = 0
    total_implicit_events = 0

    for trace in tqdm(traces, desc="Extract reasoning steps", unit="trace"):
        reasoning_steps: List[Dict[str, Any]] = []
        implicit_collaboration_events: List[Dict[str, Any]] = []
        metas: List[Dict[str, Any]] = []
        for turn in agent_dialogue_turns(trace.get("turns") or []):
            steps, implicit_events, meta = _extract_steps_from_turn(
                trace=trace,
                turn=turn,
                model_cfg=model_cfg,
            )
            metas.append(meta)
            if not steps:
                failed_turns += 1
            else:
                reasoning_steps.extend(steps)
            implicit_collaboration_events.extend(implicit_events)

        total_steps += len(reasoning_steps)
        total_implicit_events += len(implicit_collaboration_events)
        out_rows.append(
            {
                "trace_id": str(trace.get("trace_id") or ""),
                "run_id": str(trace.get("run_id") or ""),
                "case_id": str(trace.get("case_id") or ""),
                "stage": str(trace.get("stage") or "inital"),
                "model": str(trace.get("model") or ""),
                "architecture": str(trace.get("architecture") or ""),
                "reasoning_steps": reasoning_steps,
                "implicit_collaboration_events": implicit_collaboration_events,
                "extraction_meta": metas,
            }
        )

    write_jsonl(output_path, out_rows)
    return {
        "input_path": agent_traces_path,
        "output_path": output_path,
        "model_tag": model_tag,
        "model": model_cfg.model,
        "trace_count": len(out_rows),
        "step_count": total_steps,
        "implicit_collaboration_event_count": total_implicit_events,
        "failed_turns": failed_turns,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract reasoning steps from agent traces for v2.")
    parser.add_argument("--agent_traces_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--config_list_path", required=True)
    parser.add_argument("--model_tag", required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_output_tokens", type=int, default=1600)
    parser.add_argument("--max_output_tokens_cap", type=int, default=0)
    parser.add_argument("--request_interval_sec", type=float, default=0.0)
    parser.add_argument("--max_retries", type=int, default=5)
    parser.add_argument("--retry_cooldown_initial_sec", type=float, default=30.0)
    parser.add_argument("--retry_cooldown_max_sec", type=float, default=300.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--gt_cluster_path", default="")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    summary = extract_reasoning_steps_from_traces(
        agent_traces_path=args.agent_traces_path,
        output_path=args.output_path,
        config_list_path=args.config_list_path,
        model_tag=args.model_tag,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        max_output_tokens_cap=args.max_output_tokens_cap if args.max_output_tokens_cap > 0 else None,
        request_interval_sec=args.request_interval_sec,
        max_retries=args.max_retries,
        retry_cooldown_initial_sec=args.retry_cooldown_initial_sec,
        retry_cooldown_max_sec=args.retry_cooldown_max_sec,
        limit=args.limit if args.limit > 0 else None,
        gt_cluster_path=args.gt_cluster_path,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
