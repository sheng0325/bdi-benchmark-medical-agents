"""Shared request-level API key pool for LLM tasks."""

from __future__ import annotations

import heapq
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from .io_utils import append_jsonl, iter_jsonl
from .llm_client import LLMConfig, load_llm_config_by_tag


@dataclass(frozen=True)
class PoolTask:
    task_id: str
    payload: Dict[str, Any]


@dataclass
class PoolSummary:
    total_tasks: int
    completed: int
    failed: int
    worker_count: int
    cooldown_retries: int
    retry_attempts_total: int
    attempts_total: int
    resumed_final_tasks: int
    final_results: Dict[str, Dict[str, Any]]


PoolWorkerFunc = Callable[
    [PoolTask, LLMConfig, str, int],
    Tuple[Optional[Any], Dict[str, Any]],
]


def load_key_tags(path: str) -> List[str]:
    tags: List[str] = []
    seen = set()
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line in seen:
            continue
        seen.add(line)
        tags.append(line)
    if not tags:
        raise ValueError("No API key tags found in {}".format(path))
    return tags


def resolve_key_tags(
    key_tags: Optional[Sequence[str]] = None,
    key_file_path: Optional[str] = None,
) -> List[str]:
    tags: List[str] = []
    seen = set()
    for tag in key_tags or []:
        clean = str(tag).strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        tags.append(clean)
    if tags:
        return tags
    if not key_file_path:
        raise ValueError("Either key_tags or key_file_path is required.")
    return load_key_tags(key_file_path)


def load_final_checkpoint(path: str) -> Dict[str, Dict[str, Any]]:
    checkpoint = Path(path)
    if not checkpoint.exists():
        return {}
    final: Dict[str, Dict[str, Any]] = {}
    for row in iter_jsonl(str(checkpoint)):
        if row.get("status") in {"completed", "failed_skipped"}:
            final[str(row.get("task_id"))] = row
    return final


class _PoolState:
    def __init__(
        self,
        tasks: Sequence[PoolTask],
        final_results: Dict[str, Dict[str, Any]],
        checkpoint_path: str,
        task_max_attempts: int,
        cooldown_initial: float,
        cooldown_max: float,
    ) -> None:
        self.tasks_by_id = {task.task_id: task for task in tasks}
        self.final_results = dict(final_results)
        self.checkpoint_path = checkpoint_path
        self.task_max_attempts = task_max_attempts  # 0 = unlimited retries
        self.cooldown_initial = max(0.0, cooldown_initial)
        self.cooldown_max = max(0.0, cooldown_max)
        self.ready: Deque[Tuple[PoolTask, int]] = deque(
            (task, 1) for task in tasks if task.task_id not in self.final_results
        )
        self.delayed: List[Tuple[float, int, PoolTask, int, str, str]] = []
        self.seq = 0
        self.active_workers = 0
        self.cooldown_retries = 0
        self.retry_attempts_total = 0
        self.attempts_total = 0
        self.recent_errors: Deque[Dict[str, Any]] = deque(maxlen=8)
        self.started_at = time.monotonic()
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)

    @property
    def total_tasks(self) -> int:
        return len(self.tasks_by_id)

    def _move_due_locked(self) -> None:
        now = time.monotonic()
        while self.delayed and self.delayed[0][0] <= now:
            _, _, task, attempt, _, _ = heapq.heappop(self.delayed)
            if task.task_id not in self.final_results:
                self.ready.append((task, attempt))

    def get_task(self) -> Optional[Tuple[PoolTask, int]]:
        with self.cond:
            while True:
                self._move_due_locked()
                if self.ready:
                    self.active_workers += 1
                    return self.ready.popleft()
                if len(self.final_results) >= self.total_tasks:
                    return None
                wait_for = 0.5
                if self.delayed:
                    wait_for = max(0.01, self.delayed[0][0] - time.monotonic())
                self.cond.wait(timeout=wait_for)

    def finish_success(
        self,
        task: PoolTask,
        attempt: int,
        key_tag: str,
        result: Any,
        meta: Dict[str, Any],
    ) -> None:
        record = {
            "task_id": task.task_id,
            "status": "completed",
            "attempts": attempt,
            "key_tag": key_tag,
            "error_type": None,
            "result": result,
            "meta": meta or {},
        }
        with self.cond:
            self.active_workers -= 1
            self.attempts_total += 1
            self.final_results[task.task_id] = record
            append_jsonl(self.checkpoint_path, record)
            self.cond.notify_all()

    def finish_failure(
        self,
        task: PoolTask,
        attempt: int,
        key_tag: str,
        error_type: str,
    ) -> None:
        with self.cond:
            self.active_workers -= 1
            self.attempts_total += 1
            if self.task_max_attempts > 0 and attempt >= self.task_max_attempts:
                record = {
                    "task_id": task.task_id,
                    "status": "failed_skipped",
                    "attempts": attempt,
                    "key_tag": key_tag,
                    "error_type": error_type,
                    "result": None,
                    "meta": {},
                }
                self.final_results[task.task_id] = record
                append_jsonl(self.checkpoint_path, record)
            else:
                self.cooldown_retries += 1
                self.retry_attempts_total += 1
                cooldown = self._cooldown_for_attempt(attempt)
                ready_at = time.monotonic() + cooldown
                self.seq += 1
                heapq.heappush(
                    self.delayed,
                    (ready_at, self.seq, task, attempt + 1, key_tag, error_type),
                )
                self.recent_errors.append(
                    {
                        "task_id": task.task_id,
                        "key_tag": key_tag,
                        "error_type": error_type,
                        "attempt": attempt,
                        "ready_at": ready_at,
                    }
                )
            self.cond.notify_all()

    def _cooldown_for_attempt(self, attempt: int) -> float:
        if self.cooldown_initial <= 0:
            return 0.0
        delay = self.cooldown_initial * math.pow(2, max(0, attempt - 1))
        if self.cooldown_max > 0:
            delay = min(delay, self.cooldown_max)
        return delay

    def snapshot(self) -> Dict[str, Any]:
        with self.cond:
            self._move_due_locked()
            now = time.monotonic()
            completed = sum(1 for row in self.final_results.values() if row.get("status") == "completed")
            failed = sum(1 for row in self.final_results.values() if row.get("status") == "failed_skipped")
            done = len(self.final_results)
            elapsed_min = max((now - self.started_at) / 60.0, 1e-9)
            rate = done / elapsed_min
            remaining = max(self.total_tasks - done, 0)
            eta_min = remaining / rate if rate > 0 else None
            recent_errors = []
            for item in list(self.recent_errors):
                copied = dict(item)
                copied["cooldown_remaining_sec"] = max(0.0, item["ready_at"] - now)
                recent_errors.append(copied)
            return {
                "active_workers": self.active_workers,
                "completed": completed,
                "done": done,
                "total": self.total_tasks,
                "ready": len(self.ready),
                "cooldown": len(self.delayed),
                "failed": failed,
                "cooldown_retries": self.cooldown_retries,
                "retry_attempts_total": self.retry_attempts_total,
                "attempts_total": self.attempts_total,
                "tasks_per_min": rate,
                "eta_min": eta_min,
                "recent_errors": recent_errors,
            }


def run_task_pool(
    tasks: Sequence[PoolTask],
    checkpoint_path: str,
    key_tags: Sequence[str],
    config_list_path: str,
    worker_func: PoolWorkerFunc,
    temperature: float = 0.0,
    max_output_tokens: int = 1800,
    max_output_tokens_cap: Optional[int] = None,
    request_interval_sec: float = 1.0,
    task_max_attempts: int = 5,
    retry_cooldown_initial: float = 30.0,
    retry_cooldown_max: float = 300.0,
    progress_interval: float = 5.0,
    emit_progress: bool = True,
    log_path: Optional[str] = None,
    fail_on_failed_tasks: bool = False,
) -> PoolSummary:
    if not key_tags:
        raise ValueError("task pool requires at least one key tag")

    model_cfgs = {
        tag: load_llm_config_by_tag(
            tag=tag,
            config_list_path=config_list_path,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            max_output_tokens_cap=max_output_tokens_cap,
            max_retries=1,  # one LLM-level retry for transient errors (json_parse, connection) before pool escalates
            log_retries=False,
            request_interval_sec=0.0,
        )
        for tag in key_tags
    }
    checkpoint = load_final_checkpoint(checkpoint_path)
    resumed_final_tasks = len([task for task in tasks if task.task_id in checkpoint])
    state = _PoolState(
        tasks=tasks,
        final_results=checkpoint,
        checkpoint_path=checkpoint_path,
        task_max_attempts=task_max_attempts,
        cooldown_initial=retry_cooldown_initial,
        cooldown_max=retry_cooldown_max,
    )

    def emit(line: str) -> None:
        if emit_progress:
            print(line, flush=True)
        if log_path:
            append_jsonl(log_path, {"event": "progress_text", "message": line, "time": time.time()})

    def worker(key_tag: str) -> None:
        cfg = model_cfgs[key_tag]
        last_request_at = 0.0
        while True:
            item = state.get_task()
            if item is None:
                return
            task, attempt = item
            try:
                now = time.monotonic()
                wait_for = request_interval_sec - (now - last_request_at)
                if wait_for > 0:
                    time.sleep(wait_for)
                last_request_at = time.monotonic()
                result, meta = worker_func(task, cfg, key_tag, attempt)
                if result is None:
                    state.finish_failure(
                        task=task,
                        attempt=attempt,
                        key_tag=key_tag,
                        error_type=str((meta or {}).get("error_type") or "task_failed"),
                    )
                else:
                    state.finish_success(
                        task=task,
                        attempt=attempt,
                        key_tag=key_tag,
                        result=result,
                        meta=meta or {},
                    )
            except Exception as exc:  # pragma: no cover - defensive for live APIs
                state.finish_failure(
                    task=task,
                    attempt=attempt,
                    key_tag=key_tag,
                    error_type="exception_{}".format(type(exc).__name__),
                )

    threads = [threading.Thread(target=worker, args=(tag,), daemon=True) for tag in key_tags]
    for thread in threads:
        thread.start()

    next_progress = 0.0
    while any(thread.is_alive() for thread in threads):
        now = time.monotonic()
        if emit_progress and progress_interval > 0 and now >= next_progress:
            _emit_progress_snapshot(state, len(key_tags), emit)
            next_progress = now + progress_interval
        time.sleep(0.05)

    for thread in threads:
        thread.join()
    if emit_progress:
        _emit_progress_snapshot(state, len(key_tags), emit)

    completed = sum(1 for row in state.final_results.values() if row.get("status") == "completed")
    failed = sum(1 for row in state.final_results.values() if row.get("status") == "failed_skipped")
    if failed and fail_on_failed_tasks:
        raise RuntimeError(
            "LLM task pool failed: failed_skipped={} total_tasks={}".format(
                failed,
                len(tasks),
            )
        )
    return PoolSummary(
        total_tasks=len(tasks),
        completed=completed,
        failed=failed,
        worker_count=len(key_tags),
        cooldown_retries=state.cooldown_retries,
        retry_attempts_total=state.retry_attempts_total,
        attempts_total=state.attempts_total,
        resumed_final_tasks=resumed_final_tasks,
        final_results=state.final_results,
    )


def _emit_progress_snapshot(state: _PoolState, worker_count: int, emit: Callable[[str], None]) -> None:
    snap = state.snapshot()
    eta = "-"
    if snap["eta_min"] is not None:
        eta = "{:.1f}m".format(snap["eta_min"])
    emit(
        "LLM pool: workers={}/{} done={}/{} ready={} cooldown={} failed_skipped={} "
        "retries={} attempts={} rate={:.1f}/min eta={}".format(
            snap["active_workers"],
            worker_count,
            snap["done"],
            snap["total"],
            snap["ready"],
            snap["cooldown"],
            snap["failed"],
            snap["cooldown_retries"],
            snap["attempts_total"],
            snap["tasks_per_min"],
            eta,
        )
    )
    for error in snap["recent_errors"][-5:]:
        emit(
            "  retry cooldown: task={} key={} error={} attempt={} remaining={:.1f}s".format(
                error["task_id"],
                error["key_tag"],
                error["error_type"],
                error["attempt"],
                error["cooldown_remaining_sec"],
            )
        )
