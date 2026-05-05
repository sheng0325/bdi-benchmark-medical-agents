"""Request-level API-key pool runner for v2 GT cluster BDI extraction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .gt_bdi_extractor import _parse_case_from_bdi_cases
from .gt_cluster_extractor import _extract_gt_clusters_single_case
from .io_utils import iter_jsonl, maybe_write_json, write_jsonl
from .llm_client import LLMConfig
from .llm_task_pool import PoolTask, resolve_key_tags, run_task_pool


GtClusterExtractor = Callable[
    [Dict[str, Any], LLMConfig],
    Tuple[Optional[Dict[str, Any]], Dict[str, Any]],
]


def _case_key(case_id: Any, stage: Any) -> str:
    return "{}|{}".format(case_id, stage or "inital")


def _select_rows(
    rows: Sequence[Dict[str, Any]],
    case_ids: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    batch_start: int = 0,
    batch_size: int = 0,
    stage_filter: str = "",
) -> List[Tuple[int, Dict[str, Any]]]:
    selected_case_ids = {str(case_id) for case_id in (case_ids or []) if str(case_id).strip()}
    stage_filter = str(stage_filter or "").strip()
    indexed: List[Tuple[int, Dict[str, Any]]] = []
    for original_index, row in enumerate(rows):
        if selected_case_ids and str(row.get("case_id") or "") not in selected_case_ids:
            continue
        if stage_filter and str(row.get("stage") or "inital") != stage_filter:
            continue
        indexed.append((original_index, row))
    if batch_start > 0:
        indexed = indexed[batch_start:]
    if batch_size > 0:
        indexed = indexed[:batch_size]
    if limit:
        indexed = indexed[:limit]
    return indexed


def _load_case_ids(path: Optional[str]) -> Optional[List[str]]:
    if not path:
        return None
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _task_from_row(original_index: int, row: Dict[str, Any]) -> PoolTask:
    case_id = str(row.get("case_id") or "")
    stage = str(row.get("stage") or "inital")
    return PoolTask(
        task_id=_case_key(case_id, stage),
        payload={"row": row, "original_index": original_index},
    )


def run_gt_cluster_extract_pool_rows(
    rows: Sequence[Dict[str, Any]],
    output_path: str,
    checkpoint_path: str,
    config_list_path: str,
    key_tags: Sequence[str],
    temperature: float = 0.0,
    max_output_tokens: int = 2400,
    max_output_tokens_cap: Optional[int] = None,
    request_interval_sec: float = 1.0,
    task_max_attempts: int = 5,
    retry_cooldown_initial: float = 30.0,
    retry_cooldown_max: float = 300.0,
    progress_interval: float = 5.0,
    case_ids: Optional[Sequence[str]] = None,
    stage_filter: str = "",
    limit: Optional[int] = None,
    batch_start: int = 0,
    batch_size: int = 0,
    emit_progress: bool = True,
    log_path: Optional[str] = None,
    summary_path: Optional[str] = None,
    extractor: GtClusterExtractor = _extract_gt_clusters_single_case,
) -> Dict[str, Any]:
    selected_rows = _select_rows(
        rows=rows,
        case_ids=case_ids,
        stage_filter=stage_filter,
        limit=limit,
        batch_start=batch_start,
        batch_size=batch_size,
    )
    tasks = [_task_from_row(original_index, row) for original_index, row in selected_rows]

    def worker(task: PoolTask, model_cfg: LLMConfig, key_tag: str, attempt: int):
        case_data = _parse_case_from_bdi_cases(task.payload["row"])
        result, meta = extractor(case_data, model_cfg)
        if result is None:
            return None, meta
        result = dict(result)
        result["_original_index"] = int(task.payload["original_index"])
        result.setdefault("extraction_meta", {})
        if isinstance(result["extraction_meta"], dict):
            result["extraction_meta"]["key_tag"] = key_tag
            result["extraction_meta"]["pool_attempt"] = attempt
        return result, meta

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

    extracted_rows = [
        row["result"]
        for row in pool_summary.final_results.values()
        if row.get("status") == "completed" and row.get("result") is not None
    ]
    extracted_rows.sort(key=lambda row: int(row.get("_original_index", 0)))
    write_jsonl(output_path, extracted_rows)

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
    failed_tasks.sort(key=lambda row: str(row.get("task_id") or ""))
    summary = {
        "stage": "gt_cluster_extract",
        "mode": "pool",
        "output_path": output_path,
        "checkpoint_path": checkpoint_path,
        "config_list_path": config_list_path,
        "worker_count": pool_summary.worker_count,
        "total_cases": len(tasks),
        "stage_filter": stage_filter,
        "extracted": len(extracted_rows),
        "failed": len(failed_tasks),
        "failed_tasks": failed_tasks[:50],
        "cooldown_retries": pool_summary.cooldown_retries,
        "retry_attempts_total": pool_summary.retry_attempts_total,
        "attempts_total": pool_summary.attempts_total,
        "resumed_final_tasks": pool_summary.resumed_final_tasks,
        "request_interval_sec": request_interval_sec,
        "task_max_attempts": task_max_attempts,
        "retry_cooldown_initial": retry_cooldown_initial,
        "retry_cooldown_max": retry_cooldown_max,
    }
    maybe_write_json(summary_path, summary)
    return summary


def run_gt_cluster_extract_pool(
    bdi_cases_path: str,
    output_path: str,
    checkpoint_path: str,
    config_list_path: str,
    key_tags: Optional[Sequence[str]] = None,
    key_file_path: Optional[str] = None,
    temperature: float = 0.0,
    max_output_tokens: int = 2400,
    max_output_tokens_cap: Optional[int] = None,
    request_interval_sec: float = 1.0,
    task_max_attempts: int = 5,
    retry_cooldown_initial: float = 30.0,
    retry_cooldown_max: float = 300.0,
    progress_interval: float = 5.0,
    case_ids_file: Optional[str] = None,
    stage_filter: str = "",
    limit: Optional[int] = None,
    batch_start: int = 0,
    batch_size: int = 0,
    emit_progress: bool = True,
    log_path: Optional[str] = None,
    summary_path: Optional[str] = None,
) -> Dict[str, Any]:
    tags = resolve_key_tags(key_tags=key_tags, key_file_path=key_file_path)
    rows = list(iter_jsonl(bdi_cases_path))
    case_ids = _load_case_ids(case_ids_file)
    return run_gt_cluster_extract_pool_rows(
        rows=rows,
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
        case_ids=case_ids,
        stage_filter=stage_filter,
        limit=limit,
        batch_start=batch_start,
        batch_size=batch_size,
        emit_progress=emit_progress,
        log_path=log_path,
        summary_path=summary_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v2 GT cluster BDI extraction with an API-key pool.")
    parser.add_argument("--bdi-cases-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--config-list-path", required=True)
    parser.add_argument("--key-file-path", default=None)
    parser.add_argument("--key-tag", action="append", default=[])
    parser.add_argument("--summary-path", default=None)
    parser.add_argument("--log-path", default=None)
    parser.add_argument("--case-ids-file", default=None)
    parser.add_argument("--stage-filter", default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=2400)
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

    summary = run_gt_cluster_extract_pool(
        bdi_cases_path=args.bdi_cases_path,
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
        case_ids_file=args.case_ids_file,
        stage_filter=args.stage_filter,
        limit=args.limit if args.limit > 0 else None,
        batch_start=args.batch_start,
        batch_size=args.batch_size,
        log_path=args.log_path,
        summary_path=args.summary_path,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
