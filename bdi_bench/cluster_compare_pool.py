"""Request-level API-key pool runner for v2 cluster comparison."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional, Sequence

from .cluster_comparator import compare_gt_agent_clusters
from .io_utils import iter_jsonl, maybe_write_json, write_jsonl
from .llm_client import LLMConfig
from .llm_task_pool import PoolTask, resolve_key_tags, run_task_pool


def _case_key(case_id: Any, stage: Any) -> str:
    return "{}|{}".format(case_id, stage or "inital")


def _select_reasoning_rows(
    rows: Sequence[Dict[str, Any]],
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    selected = list(rows)
    if limit:
        selected = selected[:limit]
    return selected


def run_cluster_compare_pool(
    gt_cluster_path: str,
    reasoning_steps_path: str,
    output_path: str,
    checkpoint_path: str,
    config_list_path: str,
    key_tags: Optional[Sequence[str]] = None,
    key_file_path: Optional[str] = None,
    agent_traces_path: str = "",
    temperature: float = 0.0,
    request_interval_sec: float = 1.0,
    task_max_attempts: int = 5,
    retry_cooldown_initial: float = 30.0,
    retry_cooldown_max: float = 300.0,
    progress_interval: float = 5.0,
    limit: Optional[int] = None,
    emit_progress: bool = True,
    log_path: Optional[str] = None,
    summary_path: Optional[str] = None,
) -> Dict[str, Any]:
    tags = resolve_key_tags(key_tags=key_tags, key_file_path=key_file_path)
    gt_cluster_map = {
        _case_key(row.get("case_id"), row.get("stage")): row
        for row in iter_jsonl(gt_cluster_path)
    }
    reasoning_rows = _select_reasoning_rows(list(iter_jsonl(reasoning_steps_path)), limit=limit)

    agent_trace_map: Dict[str, Dict[str, Any]] = {}
    if agent_traces_path:
        for trace in iter_jsonl(agent_traces_path):
            agent_trace_map[_case_key(trace.get("case_id"), trace.get("stage"))] = trace

    tasks: List[PoolTask] = []
    skipped_cases = 0
    for original_index, reasoning_row in enumerate(reasoning_rows):
        key = _case_key(reasoning_row.get("case_id"), reasoning_row.get("stage"))
        gt_cluster_bdi = gt_cluster_map.get(key)
        if gt_cluster_bdi is None:
            skipped_cases += 1
            continue
        tasks.append(
            PoolTask(
                task_id=key,
                payload={
                    "gt_cluster_bdi": gt_cluster_bdi,
                    "reasoning_trace": reasoning_row,
                    "agent_trace": agent_trace_map.get(key),
                    "original_index": original_index,
                },
            )
        )

    def worker(task: PoolTask, model_cfg: LLMConfig, key_tag: str, attempt: int):
        result = compare_gt_agent_clusters(
            gt_cluster_bdi=task.payload["gt_cluster_bdi"],
            reasoning_trace=task.payload["reasoning_trace"],
            model_cfg=model_cfg,
            agent_trace=task.payload.get("agent_trace"),
        )
        result["_original_index"] = int(task.payload["original_index"])
        result.setdefault("comparison_meta", {})
        result["comparison_meta"].update({"key_tag": key_tag, "pool_attempt": attempt})
        return result, {"error_type": None}

    pool_summary = run_task_pool(
        tasks=tasks,
        checkpoint_path=checkpoint_path,
        key_tags=list(tags),
        config_list_path=config_list_path,
        worker_func=worker,
        temperature=temperature,
        request_interval_sec=request_interval_sec,
        task_max_attempts=task_max_attempts,
        retry_cooldown_initial=retry_cooldown_initial,
        retry_cooldown_max=retry_cooldown_max,
        progress_interval=progress_interval,
        emit_progress=emit_progress,
        log_path=log_path,
        fail_on_failed_tasks=True,
    )

    out_rows = [
        row["result"]
        for row in pool_summary.final_results.values()
        if row.get("status") == "completed" and row.get("result") is not None
    ]
    out_rows.sort(key=lambda row: int(row.get("_original_index", 0)))
    write_jsonl(output_path, out_rows)

    summary = {
        "stage": "cluster_compare",
        "mode": "pool",
        "gt_cluster_path": gt_cluster_path,
        "reasoning_steps_path": reasoning_steps_path,
        "agent_traces_path": agent_traces_path,
        "output_path": output_path,
        "checkpoint_path": checkpoint_path,
        "config_list_path": config_list_path,
        "worker_count": pool_summary.worker_count,
        "cases_compared": len(out_rows),
        "cases_skipped": skipped_cases,
        "failed": pool_summary.failed,
        "cooldown_retries": pool_summary.cooldown_retries,
        "retry_attempts_total": pool_summary.retry_attempts_total,
        "attempts_total": pool_summary.attempts_total,
        "resumed_final_tasks": pool_summary.resumed_final_tasks,
        "request_interval_sec": request_interval_sec,
        "task_max_attempts": task_max_attempts,
    }
    maybe_write_json(summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v2 cluster comparison with an API-key pool.")
    parser.add_argument("--gt-cluster-path", required=True)
    parser.add_argument("--reasoning-steps-path", required=True)
    parser.add_argument("--agent-traces-path", default="")
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--config-list-path", required=True)
    parser.add_argument("--key-file-path", default=None)
    parser.add_argument("--key-tag", action="append", default=[])
    parser.add_argument("--summary-path", default=None)
    parser.add_argument("--log-path", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--request-interval", type=float, default=1.0)
    parser.add_argument("--task-max-attempts", type=int, default=5)
    parser.add_argument("--retry-cooldown-initial", type=float, default=30.0)
    parser.add_argument("--retry-cooldown-max", type=float, default=300.0)
    parser.add_argument("--progress-interval", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    summary = run_cluster_compare_pool(
        gt_cluster_path=args.gt_cluster_path,
        reasoning_steps_path=args.reasoning_steps_path,
        output_path=args.output_path,
        checkpoint_path=args.checkpoint_path,
        config_list_path=args.config_list_path,
        key_tags=args.key_tag,
        key_file_path=args.key_file_path,
        agent_traces_path=args.agent_traces_path,
        temperature=args.temperature,
        request_interval_sec=args.request_interval,
        task_max_attempts=args.task_max_attempts,
        retry_cooldown_initial=args.retry_cooldown_initial,
        retry_cooldown_max=args.retry_cooldown_max,
        progress_interval=args.progress_interval,
        limit=args.limit if args.limit > 0 else None,
        log_path=args.log_path,
        summary_path=args.summary_path,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
