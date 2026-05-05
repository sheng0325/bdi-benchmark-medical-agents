"""Request-level API-key pool runner for v2 reasoning-step extraction."""

from __future__ import annotations

import argparse
import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .agent_turns import agent_dialogue_turns
from .io_utils import iter_jsonl, maybe_write_json, write_jsonl
from .llm_client import LLMConfig
from .llm_task_pool import PoolTask, resolve_key_tags, run_task_pool
from .reasoning_step_extractor import _extract_steps_from_turn


ReasoningStepExtractor = Callable[
    [Dict[str, Any], Dict[str, Any], LLMConfig],
    Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]],
]


def _trace_key(case_id: Any, stage: Any) -> str:
    return "{}|{}".format(case_id, stage or "inital")


def _attach_gt_clusters(
    traces: Sequence[Dict[str, Any]],
    gt_cluster_path: str = "",
) -> List[Dict[str, Any]]:
    if not gt_cluster_path:
        return [dict(trace) for trace in traces]
    gt_map = {
        _trace_key(row.get("case_id"), row.get("stage")): row.get("gt_evidence_clusters") or []
        for row in iter_jsonl(gt_cluster_path)
    }
    enriched: List[Dict[str, Any]] = []
    for trace in traces:
        row = dict(trace)
        key = _trace_key(row.get("case_id"), row.get("stage"))
        row["gt_evidence_clusters"] = gt_map.get(key, [])
        enriched.append(row)
    return enriched


def _select_traces(
    traces: Sequence[Dict[str, Any]],
    limit: Optional[int] = None,
    batch_start: int = 0,
    batch_size: int = 0,
) -> List[Tuple[int, Dict[str, Any]]]:
    indexed = list(enumerate(traces))
    if batch_start > 0:
        indexed = indexed[batch_start:]
    if batch_size > 0:
        indexed = indexed[:batch_size]
    if limit:
        indexed = indexed[:limit]
    return indexed


def _build_tasks(indexed_traces: Sequence[Tuple[int, Dict[str, Any]]]) -> List[PoolTask]:
    tasks: List[PoolTask] = []
    for original_index, trace in indexed_traces:
        trace_id = str(trace.get("trace_id") or "")
        for turn in agent_dialogue_turns(trace.get("turns") or []):
            turn_id = int(turn.get("turn_id") or 0)
            tasks.append(
                PoolTask(
                    task_id="{}|turn|{}".format(trace_id or _trace_key(trace.get("case_id"), trace.get("stage")), turn_id),
                    payload={
                        "trace": trace,
                        "turn": turn,
                        "original_index": original_index,
                    },
                )
            )
    return tasks


def run_reasoning_step_extract_pool_rows(
    traces: Sequence[Dict[str, Any]],
    output_path: str,
    checkpoint_path: str,
    config_list_path: str,
    key_tags: Sequence[str],
    temperature: float = 0.0,
    max_output_tokens: int = 1800,
    max_output_tokens_cap: Optional[int] = None,
    request_interval_sec: float = 1.0,
    task_max_attempts: int = 5,
    retry_cooldown_initial: float = 30.0,
    retry_cooldown_max: float = 300.0,
    progress_interval: float = 5.0,
    limit: Optional[int] = None,
    batch_start: int = 0,
    batch_size: int = 0,
    emit_progress: bool = True,
    log_path: Optional[str] = None,
    summary_path: Optional[str] = None,
    extractor: ReasoningStepExtractor = _extract_steps_from_turn,
) -> Dict[str, Any]:
    indexed_traces = _select_traces(
        traces=traces,
        limit=limit,
        batch_start=batch_start,
        batch_size=batch_size,
    )
    tasks = _build_tasks(indexed_traces)

    def worker(task: PoolTask, model_cfg: LLMConfig, key_tag: str, attempt: int):
        steps, implicit_events, meta = extractor(task.payload["trace"], task.payload["turn"], model_cfg)
        if not steps and meta.get("error_type"):
            return None, meta
        return {
            "trace_id": str(task.payload["trace"].get("trace_id") or ""),
            "case_id": str(task.payload["trace"].get("case_id") or ""),
            "stage": str(task.payload["trace"].get("stage") or "inital"),
            "turn_id": int(task.payload["turn"].get("turn_id") or 0),
            "steps": steps,
            "implicit_collaboration_events": implicit_events,
            "key_tag": key_tag,
            "pool_attempt": attempt,
            "original_index": int(task.payload["original_index"]),
        }, meta

    pool_summary = run_task_pool(
        tasks=tasks,
        checkpoint_path=checkpoint_path,
        key_tags=list(key_tags),
        config_list_path=config_list_path,
        worker_func=worker,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        max_output_tokens_cap=max_output_tokens_cap,
        request_interval_sec=request_interval_sec,
        task_max_attempts=task_max_attempts,
        retry_cooldown_initial=retry_cooldown_initial,
        retry_cooldown_max=retry_cooldown_max,
        progress_interval=progress_interval,
        emit_progress=emit_progress,
        log_path=log_path,
        fail_on_failed_tasks=True,
    )

    trace_templates: Dict[str, Dict[str, Any]] = {}
    for original_index, trace in indexed_traces:
        key = _trace_key(trace.get("case_id"), trace.get("stage"))
        trace_templates[key] = {
            "trace_id": str(trace.get("trace_id") or ""),
            "run_id": str(trace.get("run_id") or ""),
            "case_id": str(trace.get("case_id") or ""),
            "stage": str(trace.get("stage") or "inital"),
            "model": str(trace.get("model") or ""),
            "architecture": str(trace.get("architecture") or ""),
            "reasoning_steps": [],
            "implicit_collaboration_events": [],
            "extraction_meta": [],
            "_original_index": original_index,
        }

    for record in pool_summary.final_results.values():
        if record.get("status") != "completed" or record.get("result") is None:
            continue
        result = record["result"]
        key = _trace_key(result.get("case_id"), result.get("stage"))
        if key not in trace_templates:
            continue
        meta = dict(record.get("meta") or {})
        meta["key_tag"] = result.get("key_tag")
        meta["pool_attempt"] = result.get("pool_attempt")
        meta["turn_id"] = result.get("turn_id")
        trace_templates[key]["extraction_meta"].append(meta)
        trace_templates[key]["reasoning_steps"].extend(result.get("steps") or [])
        trace_templates[key]["implicit_collaboration_events"].extend(
            result.get("implicit_collaboration_events") or []
        )

    out_rows = list(trace_templates.values())
    for row in out_rows:
        row["reasoning_steps"].sort(
            key=lambda step: (int(step.get("turn_id") or 0), int(step.get("step_index") or 0))
        )
        row["implicit_collaboration_events"].sort(
            key=lambda event: (int(event.get("turn_id") or 0), int(event.get("event_index") or 0))
        )
    out_rows.sort(key=lambda row: int(row.get("_original_index", 0)))
    write_jsonl(output_path, out_rows)

    failed_tasks = [
        {
            "task_id": row.get("task_id"),
            "attempts": row.get("attempts"),
            "key_tag": row.get("key_tag"),
            "error_type": row.get("error_type"),
        }
        for row in pool_summary.final_results.values()
        if row.get("status") == "failed_skipped"
    ]
    step_count = sum(len(row.get("reasoning_steps") or []) for row in out_rows)
    implicit_event_count = sum(len(row.get("implicit_collaboration_events") or []) for row in out_rows)
    summary = {
        "stage": "reasoning_step_extract",
        "mode": "pool",
        "output_path": output_path,
        "checkpoint_path": checkpoint_path,
        "config_list_path": config_list_path,
        "worker_count": pool_summary.worker_count,
        "trace_count": len(out_rows),
        "turn_tasks": len(tasks),
        "step_count": step_count,
        "implicit_collaboration_event_count": implicit_event_count,
        "failed": len(failed_tasks),
        "failed_tasks": failed_tasks[:50],
        "cooldown_retries": pool_summary.cooldown_retries,
        "retry_attempts_total": pool_summary.retry_attempts_total,
        "attempts_total": pool_summary.attempts_total,
        "resumed_final_tasks": pool_summary.resumed_final_tasks,
        "request_interval_sec": request_interval_sec,
        "task_max_attempts": task_max_attempts,
    }
    maybe_write_json(summary_path, summary)
    return summary


def run_reasoning_step_extract_pool(
    agent_traces_path: str,
    output_path: str,
    checkpoint_path: str,
    config_list_path: str,
    key_tags: Optional[Sequence[str]] = None,
    key_file_path: Optional[str] = None,
    temperature: float = 0.0,
    max_output_tokens: int = 1800,
    max_output_tokens_cap: Optional[int] = None,
    request_interval_sec: float = 1.0,
    task_max_attempts: int = 5,
    retry_cooldown_initial: float = 30.0,
    retry_cooldown_max: float = 300.0,
    progress_interval: float = 5.0,
    limit: Optional[int] = None,
    batch_start: int = 0,
    batch_size: int = 0,
    emit_progress: bool = True,
    log_path: Optional[str] = None,
    summary_path: Optional[str] = None,
    gt_cluster_path: str = "",
) -> Dict[str, Any]:
    tags = resolve_key_tags(key_tags=key_tags, key_file_path=key_file_path)
    traces = _attach_gt_clusters(list(iter_jsonl(agent_traces_path)), gt_cluster_path=gt_cluster_path)
    return run_reasoning_step_extract_pool_rows(
        traces=traces,
        output_path=output_path,
        checkpoint_path=checkpoint_path,
        config_list_path=config_list_path,
        key_tags=tags,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        max_output_tokens_cap=max_output_tokens_cap,
        request_interval_sec=request_interval_sec,
        task_max_attempts=task_max_attempts,
        retry_cooldown_initial=retry_cooldown_initial,
        retry_cooldown_max=retry_cooldown_max,
        progress_interval=progress_interval,
        limit=limit,
        batch_start=batch_start,
        batch_size=batch_size,
        emit_progress=emit_progress,
        log_path=log_path,
        summary_path=summary_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v2 reasoning-step extraction with an API-key pool.")
    parser.add_argument("--agent-traces-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--config-list-path", required=True)
    parser.add_argument("--key-file-path", default=None)
    parser.add_argument("--key-tag", action="append", default=[])
    parser.add_argument("--summary-path", default=None)
    parser.add_argument("--log-path", default=None)
    parser.add_argument("--gt-cluster-path", default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=1800)
    parser.add_argument("--max-output-tokens-cap", type=int, default=0)
    parser.add_argument("--request-interval", type=float, default=1.0)
    parser.add_argument("--task-max-attempts", type=int, default=5)
    parser.add_argument("--retry-cooldown-initial", type=float, default=30.0)
    parser.add_argument("--retry-cooldown-max", type=float, default=300.0)
    parser.add_argument("--progress-interval", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-start", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    args = parser.parse_args()

    summary = run_reasoning_step_extract_pool(
        agent_traces_path=args.agent_traces_path,
        output_path=args.output_path,
        checkpoint_path=args.checkpoint_path,
        config_list_path=args.config_list_path,
        key_tags=args.key_tag,
        key_file_path=args.key_file_path,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        max_output_tokens_cap=args.max_output_tokens_cap if args.max_output_tokens_cap > 0 else None,
        request_interval_sec=args.request_interval,
        task_max_attempts=args.task_max_attempts,
        retry_cooldown_initial=args.retry_cooldown_initial,
        retry_cooldown_max=args.retry_cooldown_max,
        progress_interval=args.progress_interval,
        limit=args.limit if args.limit > 0 else None,
        batch_start=args.batch_start,
        batch_size=args.batch_size,
        log_path=args.log_path,
        summary_path=args.summary_path,
        gt_cluster_path=args.gt_cluster_path,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
