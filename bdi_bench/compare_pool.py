"""Request-level API-key pool runner for BDI comparison."""

import argparse
import heapq
import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from .bdi_comparator import (
    _align_intentions,
    _extract_agent_bdi_from_trace,
    _l3_judge_belief,
    _l3_judge_diagnosis,
    _l3_judge_desire,
)
from .constants import GT_COMPARISON_DEFAULTS
from .gt_metrics import (
    _diagnosis_fixed_format_match_method,
    _extract_final_diagnosis_candidate,
)
from .io_utils import append_jsonl, iter_jsonl, maybe_write_json, write_jsonl
from .llm_client import LLMConfig, load_llm_config_by_tag


@dataclass(frozen=True)
class CompareTask:
    task_id: str
    case_key: str
    case_id: str
    stage: str
    kind: str
    gt_index: int
    agent_index: int
    gt_text: str
    agent_text: str
    diagnosis_context: str = ""


JudgeFunc = Callable[[CompareTask, LLMConfig, str, int], Tuple[Optional[int], Dict[str, Any]]]


def load_compare_key_tags(path: str) -> List[str]:
    """Load config_list tags from a newline-delimited key file."""
    tags: List[str] = []
    seen = set()
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line in seen:
            continue
        seen.add(line)
        tags.append(line)
    if not tags:
        raise ValueError("No compare API key tags found in {}".format(path))
    return tags


def resolve_compare_key_tags(
    key_tags: Optional[Sequence[str]] = None,
    key_file_path: Optional[str] = None,
) -> List[str]:
    """Resolve compare pool key tags, preferring explicit tags over a key file."""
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
    return load_compare_key_tags(key_file_path)


def _case_key(case_id: Any, stage: Any) -> str:
    return "{}|{}".format(case_id, stage or "inital")


def _select_traces(
    agent_traces: Sequence[Dict[str, Any]],
    limit: Optional[int],
    batch_start: int,
    batch_size: int,
) -> List[Dict[str, Any]]:
    selected = list(agent_traces)
    if batch_start > 0:
        selected = selected[batch_start:]
    if batch_size > 0:
        selected = selected[:batch_size]
    if limit:
        selected = selected[:limit]
    return selected


def build_compare_pool_inputs(
    gt_rows: Sequence[Dict[str, Any]],
    agent_traces: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[CompareTask]]:
    """Build case inputs and full-volume belief/desire pair tasks."""
    gt_map = {
        _case_key(row.get("case_id"), row.get("stage")): row
        for row in gt_rows
    }
    case_inputs: List[Dict[str, Any]] = []
    tasks: List[CompareTask] = []

    for trace_index, trace in enumerate(agent_traces):
        case_id = str(trace.get("case_id") or "")
        stage = str(trace.get("stage") or "inital")
        key = _case_key(case_id, stage)
        gt_bdi = gt_map.get(key)
        if not gt_bdi:
            continue

        agent_bdi = _extract_agent_bdi_from_trace(trace)
        final_diagnosis_candidate, candidate_source = _extract_final_diagnosis_candidate(trace)
        diagnosis_rule_match = _diagnosis_fixed_format_match_method(
            str(gt_bdi.get("ground_truth") or ""),
            final_diagnosis_candidate,
        )
        case_inputs.append(
            {
                "case_key": key,
                "case_id": case_id,
                "stage": stage,
                "gt_bdi": gt_bdi,
                "agent_bdi": agent_bdi,
                "diagnosis_candidate": final_diagnosis_candidate,
                "diagnosis_candidate_source": candidate_source,
                "diagnosis_rule_match": diagnosis_rule_match,
                "original_index": trace.get("_original_index", trace_index),
            }
        )
        diagnosis_context = str(gt_bdi.get("ground_truth") or "")
        gt_beliefs = gt_bdi.get("gt_beliefs") or []
        agent_beliefs = agent_bdi.get("beliefs") or agent_bdi.get("beliefs_supported") or []
        for gt_index, gt_belief in enumerate(gt_beliefs):
            for agent_index, agent_belief in enumerate(agent_beliefs):
                tasks.append(
                    CompareTask(
                        task_id="{}|{}|{}|{}".format(key, "belief", gt_index, agent_index),
                        case_key=key,
                        case_id=case_id,
                        stage=stage,
                        kind="belief",
                        gt_index=gt_index,
                        agent_index=agent_index,
                        gt_text=str(gt_belief.get("text") or ""),
                        agent_text=str(agent_belief.get("text") or ""),
                        diagnosis_context=diagnosis_context,
                    )
                )

        gt_desires = gt_bdi.get("gt_desires") or []
        agent_desires = agent_bdi.get("desires") or []
        for gt_index, gt_desire in enumerate(gt_desires):
            for agent_index, agent_desire in enumerate(agent_desires):
                tasks.append(
                    CompareTask(
                        task_id="{}|{}|{}|{}".format(key, "desire", gt_index, agent_index),
                        case_key=key,
                        case_id=case_id,
                        stage=stage,
                        kind="desire",
                        gt_index=gt_index,
                        agent_index=agent_index,
                        gt_text=str(gt_desire.get("text") or ""),
                        agent_text=str(agent_desire.get("text") or ""),
                    )
                )

        if not diagnosis_rule_match:
            tasks.append(
                CompareTask(
                    task_id="{}|{}|{}|{}".format(key, "diagnosis", 0, 0),
                    case_key=key,
                    case_id=case_id,
                    stage=stage,
                    kind="diagnosis",
                    gt_index=0,
                    agent_index=0,
                    gt_text=str(gt_bdi.get("ground_truth") or ""),
                    agent_text=final_diagnosis_candidate,
                )
            )

    return case_inputs, tasks


def _load_final_checkpoint(path: str) -> Dict[str, Dict[str, Any]]:
    checkpoint = Path(path)
    if not checkpoint.exists():
        return {}
    final: Dict[str, Dict[str, Any]] = {}
    for row in iter_jsonl(str(checkpoint)):
        status = row.get("status")
        if status in {"completed", "failed_skipped"}:
            final[str(row.get("task_id"))] = row
    return final


def _default_judge(
    task: CompareTask,
    model_cfg: LLMConfig,
    key_tag: str,
    attempt: int,
) -> Tuple[Optional[int], Dict[str, Any]]:
    if task.kind == "belief":
        return _l3_judge_belief(
            gt_belief=task.gt_text,
            agent_belief=task.agent_text,
            model_cfg=model_cfg,
            diagnosis_context=task.diagnosis_context,
        )
    if task.kind == "diagnosis":
        return _l3_judge_diagnosis(
            ground_truth=task.gt_text,
            candidate_diagnosis=task.agent_text,
            model_cfg=model_cfg,
        )
    return _l3_judge_desire(
        gt_desire=task.gt_text,
        agent_desire=task.agent_text,
        model_cfg=model_cfg,
    )


class _PoolState:
    def __init__(
        self,
        tasks: Sequence[CompareTask],
        final_results: Dict[str, Dict[str, Any]],
        checkpoint_path: str,
        task_max_attempts: int,
        cooldown_initial: float,
        cooldown_max: float,
    ) -> None:
        self.tasks_by_id = {task.task_id: task for task in tasks}
        self.final_results = dict(final_results)
        self.checkpoint_path = checkpoint_path
        self.task_max_attempts = max(1, task_max_attempts)
        self.cooldown_initial = max(0.0, cooldown_initial)
        self.cooldown_max = max(0.0, cooldown_max)
        self.ready: Deque[Tuple[CompareTask, int]] = deque(
            (task, 1) for task in tasks if task.task_id not in self.final_results
        )
        self.delayed: List[Tuple[float, int, CompareTask, int, str, str]] = []
        self.seq = 0
        self.active_workers = 0
        self.cooldown_retries = 0
        self.retry_attempts_total = 0
        self.judge_attempts_total = 0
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

    def get_task(self) -> Optional[Tuple[CompareTask, int]]:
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
        task: CompareTask,
        attempt: int,
        key_tag: str,
        score: int,
        meta: Dict[str, Any],
    ) -> None:
        record = {
            "task_id": task.task_id,
            "status": "completed",
            "case_id": task.case_id,
            "stage": task.stage,
            "kind": task.kind,
            "gt_index": task.gt_index,
            "agent_index": task.agent_index,
            "score": int(score),
            "attempts": attempt,
            "key_tag": key_tag,
            "error_type": None,
            "usage": meta.get("usage"),
        }
        with self.cond:
            self.active_workers -= 1
            self.judge_attempts_total += 1
            self.final_results[task.task_id] = record
            append_jsonl(self.checkpoint_path, record)
            self.cond.notify_all()

    def finish_failure(
        self,
        task: CompareTask,
        attempt: int,
        key_tag: str,
        error_type: str,
    ) -> None:
        with self.cond:
            self.active_workers -= 1
            self.judge_attempts_total += 1
            if attempt >= self.task_max_attempts:
                record = {
                    "task_id": task.task_id,
                    "status": "failed_skipped",
                    "case_id": task.case_id,
                    "stage": task.stage,
                    "kind": task.kind,
                    "gt_index": task.gt_index,
                    "agent_index": task.agent_index,
                    "score": None,
                    "attempts": attempt,
                    "key_tag": key_tag,
                    "error_type": error_type,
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
            completed = sum(
                1 for row in self.final_results.values() if row.get("status") == "completed"
            )
            failed = sum(
                1 for row in self.final_results.values() if row.get("status") == "failed_skipped"
            )
            elapsed_min = max((now - self.started_at) / 60.0, 1e-9)
            done = len(self.final_results)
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
                "judge_attempts_total": self.judge_attempts_total,
                "tasks_per_min": rate,
                "eta_min": eta_min,
                "recent_errors": recent_errors,
            }


def _run_workers(
    tasks: Sequence[CompareTask],
    final_results: Dict[str, Dict[str, Any]],
    checkpoint_path: str,
    key_tags: Sequence[str],
    config_list_path: str,
    temperature: float,
    request_interval_sec: float,
    task_max_attempts: int,
    retry_cooldown_initial: float,
    retry_cooldown_max: float,
    progress_interval: float,
    emit_progress: bool,
    log_path: Optional[str],
    judge_func: JudgeFunc,
) -> _PoolState:
    model_cfgs = {
        tag: load_llm_config_by_tag(
            tag=tag,
            config_list_path=config_list_path,
            temperature=temperature,
            max_retries=0,
            log_retries=False,
            request_interval_sec=0.0,
        )
        for tag in key_tags
    }
    state = _PoolState(
        tasks=tasks,
        final_results=final_results,
        checkpoint_path=checkpoint_path,
        task_max_attempts=task_max_attempts,
        cooldown_initial=retry_cooldown_initial,
        cooldown_max=retry_cooldown_max,
    )

    def emit(line: str) -> None:
        if emit_progress:
            print(line, flush=True)
        if log_path:
            append_jsonl(
                log_path,
                {
                    "event": "progress_text",
                    "message": line,
                    "time": time.time(),
                },
            )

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
                score, meta = judge_func(task, cfg, key_tag, attempt)
                if score is None:
                    state.finish_failure(
                        task=task,
                        attempt=attempt,
                        key_tag=key_tag,
                        error_type=str((meta or {}).get("error_type") or "judge_failed"),
                    )
                else:
                    state.finish_success(
                        task=task,
                        attempt=attempt,
                        key_tag=key_tag,
                        score=int(score),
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
    return state


def _emit_progress_snapshot(state: _PoolState, worker_count: int, emit: Callable[[str], None]) -> None:
    snap = state.snapshot()
    eta = "-"
    if snap["eta_min"] is not None:
        eta = "{:.1f}m".format(snap["eta_min"])
    emit(
        "Compare pool: workers={}/{} done={}/{} ready={} cooldown={} failed_skipped={} "
        "retries={} attempts={} rate={:.1f}/min eta={}".format(
            snap["active_workers"],
            worker_count,
            snap["done"],
            snap["total"],
            snap["ready"],
            snap["cooldown"],
            snap["failed"],
            snap["cooldown_retries"],
            snap["judge_attempts_total"],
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


def _build_case_comparison(
    case_input: Dict[str, Any],
    final_results: Dict[str, Dict[str, Any]],
    l2_threshold: Optional[float],
    l3_range_low: Optional[float],
    l3_range_high: Optional[float],
    l3_score_threshold: Optional[int],
) -> Dict[str, Any]:
    if l2_threshold is None:
        l2_threshold = GT_COMPARISON_DEFAULTS.get("l2_similarity_threshold", 0.6)
    if l3_range_low is None:
        l3_range_low = GT_COMPARISON_DEFAULTS.get("l3_range_low", 0.3)
    if l3_range_high is None:
        l3_range_high = GT_COMPARISON_DEFAULTS.get("l3_range_high", 0.7)
    if l3_score_threshold is None:
        l3_score_threshold = int(GT_COMPARISON_DEFAULTS.get("l3_score_threshold", 4))

    gt_bdi = case_input["gt_bdi"]
    agent_bdi = case_input["agent_bdi"]
    case_key = case_input["case_key"]
    gt_beliefs = gt_bdi.get("gt_beliefs") or []
    gt_desires = gt_bdi.get("gt_desires") or []
    gt_intentions = gt_bdi.get("gt_intentions") or []
    agent_beliefs = agent_bdi.get("beliefs") or agent_bdi.get("beliefs_supported") or []
    agent_desires = agent_bdi.get("desires") or []
    agent_intentions = agent_bdi.get("intentions") or []

    l3_calls_total = 0
    belief_comparisons = []
    for gt_index, gt_belief in enumerate(gt_beliefs):
        best_match = None
        best_score = 0
        best_agent_evidence_ids: List[str] = []
        calls = 0
        for agent_index, agent_belief in enumerate(agent_beliefs):
            task_id = "{}|{}|{}|{}".format(case_key, "belief", gt_index, agent_index)
            result = final_results.get(task_id)
            if not result:
                continue
            calls += 1
            score = result.get("score")
            if result.get("status") == "completed" and score is not None and int(score) >= l3_score_threshold:
                if int(score) > best_score:
                    best_score = int(score)
                    best_match = str(agent_belief.get("text") or "")
                    best_agent_evidence_ids = (
                        agent_belief.get("evidence_ids")
                        or agent_belief.get("candidate_evidence_ids")
                        or []
                    )
        l3_calls_total += calls
        belief_comparisons.append(
            {
                "gt_belief": str(gt_belief.get("text") or ""),
                "matched_agent_belief": best_match,
                "match_score": best_score,
                "match_layer": 3 if best_match is not None else 0,
                "match_method": "llm_semantic_pool",
                "gt_evidence_ids": gt_belief.get("evidence_ids") or [],
                "agent_evidence_ids": best_agent_evidence_ids,
                "matched": best_match is not None,
                "l3_calls": calls,
            }
        )

    desire_comparisons = []
    for gt_index, gt_desire in enumerate(gt_desires):
        best_match = None
        best_score = 0
        calls = 0
        for agent_index, agent_desire in enumerate(agent_desires):
            task_id = "{}|{}|{}|{}".format(case_key, "desire", gt_index, agent_index)
            result = final_results.get(task_id)
            if not result:
                continue
            calls += 1
            score = result.get("score")
            if result.get("status") == "completed" and score is not None and int(score) >= l3_score_threshold:
                if int(score) > best_score:
                    best_score = int(score)
                    best_match = str(agent_desire.get("text") or "")
        l3_calls_total += calls
        desire_comparisons.append(
            {
                "gt_desire": str(gt_desire.get("text") or ""),
                "gt_desire_type": str(gt_desire.get("desire_type") or ""),
                "matched_agent_desire": best_match,
                "match_score": best_score,
                "match_layer": 3 if best_match is not None else 0,
                "match_method": "llm_semantic_pool",
                "matched": best_match is not None,
                "l3_calls": calls,
            }
        )

    intention_alignment = _align_intentions(gt_intentions, agent_intentions)
    matched_beliefs = sum(1 for row in belief_comparisons if row.get("matched"))
    matched_desires = sum(1 for row in desire_comparisons if row.get("matched"))
    bc = matched_beliefs / len(gt_beliefs) if gt_beliefs else 0.0
    bd = matched_desires / len(gt_desires) if gt_desires else 0.0
    bf = 1.0 - bc

    ground_truth = str(gt_bdi.get("ground_truth") or "")
    diagnosis_candidate = str(case_input.get("diagnosis_candidate") or "")
    diagnosis_source = str(case_input.get("diagnosis_candidate_source") or "")
    diagnosis_rule_match = str(case_input.get("diagnosis_rule_match") or "")
    diagnosis_score = 0
    diagnosis_match_method = diagnosis_rule_match or "llm_semantic_pool"
    diagnosis_l3_calls = 0
    if diagnosis_rule_match in {"exact", "normalized_exact"}:
        diagnosis_score = 5
    elif diagnosis_rule_match in {"missing_ground_truth", "missing_candidate"}:
        diagnosis_score = 0
    else:
        task_id = "{}|{}|{}|{}".format(case_key, "diagnosis", 0, 0)
        result = final_results.get(task_id)
        if result:
            diagnosis_l3_calls = 1
            score = result.get("score")
            if result.get("status") == "completed" and score is not None:
                diagnosis_score = max(0, min(5, int(score)))
            elif result.get("status") == "failed_skipped":
                diagnosis_match_method = "llm_semantic_pool_failed"
        else:
            diagnosis_match_method = "llm_semantic_pool_missing"
    l3_calls_total += diagnosis_l3_calls
    diagnosis_comparison = {
        "ground_truth": ground_truth,
        "final_diagnosis_candidate": diagnosis_candidate,
        "candidate_source": diagnosis_source,
        "match_score": diagnosis_score,
        "match_method": diagnosis_match_method,
        "matched": diagnosis_score >= l3_score_threshold,
        "l3_calls": diagnosis_l3_calls,
    }
    dc_score = diagnosis_score / 5.0

    return {
        "case_id": case_input["case_id"],
        "stage": case_input["stage"],
        "ground_truth": ground_truth,
        "gt_belief_count": len(gt_beliefs),
        "gt_desire_count": len(gt_desires),
        "agent_belief_count": len(agent_beliefs),
        "agent_desire_count": len(agent_desires),
        "belief_comparisons": belief_comparisons,
        "desire_comparisons": desire_comparisons,
        "diagnosis_comparison": diagnosis_comparison,
        "intention_alignment": intention_alignment,
        "metrics": {
            "BC": round(bc, 6),
            "BD": round(bd, 6),
            "BF": round(bf, 6),
            "DC_score": round(dc_score, 6),
            "IT_align": round(intention_alignment.get("alignment_score", 0.0), 6),
        },
        "l3_calls_total": l3_calls_total,
        "comparison_params": {
            "semantic_compare_mode": "llm_full_pool",
            "intention_compare_mode": "rule_sequence_alignment",
            "l2_threshold": l2_threshold,
            "l3_range_low": l3_range_low,
            "l3_range_high": l3_range_high,
            "l3_score_threshold": l3_score_threshold,
        },
        "_original_index": case_input["original_index"],
    }


def run_compare_pool_rows(
    gt_rows: Sequence[Dict[str, Any]],
    agent_traces: Sequence[Dict[str, Any]],
    output_path: str,
    checkpoint_path: str,
    config_list_path: str,
    key_tags: Sequence[str],
    temperature: float = 0.0,
    l2_threshold: Optional[float] = None,
    l3_range_low: Optional[float] = None,
    l3_range_high: Optional[float] = None,
    request_interval_sec: float = 1.0,
    task_max_attempts: int = 5,
    retry_cooldown_initial: float = 30.0,
    retry_cooldown_max: float = 300.0,
    progress_interval: float = 5.0,
    emit_progress: bool = True,
    log_path: Optional[str] = None,
    judge_func: JudgeFunc = _default_judge,
) -> Dict[str, Any]:
    if not key_tags:
        raise ValueError("compare pool requires at least one key tag")

    case_inputs, tasks = build_compare_pool_inputs(gt_rows, agent_traces)
    checkpoint = _load_final_checkpoint(checkpoint_path)
    resumed_final_tasks = len([task for task in tasks if task.task_id in checkpoint])
    state = _run_workers(
        tasks=tasks,
        final_results=checkpoint,
        checkpoint_path=checkpoint_path,
        key_tags=list(key_tags),
        config_list_path=config_list_path,
        temperature=temperature,
        request_interval_sec=request_interval_sec,
        task_max_attempts=task_max_attempts,
        retry_cooldown_initial=retry_cooldown_initial,
        retry_cooldown_max=retry_cooldown_max,
        progress_interval=progress_interval,
        emit_progress=emit_progress,
        log_path=log_path,
        judge_func=judge_func,
    )
    final_results = state.final_results
    comparisons = [
        _build_case_comparison(
            case_input=case_input,
            final_results=final_results,
            l2_threshold=l2_threshold,
            l3_range_low=l3_range_low,
            l3_range_high=l3_range_high,
            l3_score_threshold=None,
        )
        for case_input in case_inputs
    ]
    comparisons.sort(key=lambda row: row.get("_original_index", 0))
    write_jsonl(output_path, comparisons)

    completed_tasks = sum(1 for row in final_results.values() if row.get("status") == "completed")
    failed_skipped_tasks = sum(
        1 for row in final_results.values() if row.get("status") == "failed_skipped"
    )
    avg_bc = (
        sum(row.get("metrics", {}).get("BC", 0) for row in comparisons) / len(comparisons)
        if comparisons
        else 0.0
    )
    avg_bd = (
        sum(row.get("metrics", {}).get("BD", 0) for row in comparisons) / len(comparisons)
        if comparisons
        else 0.0
    )
    avg_dc_score = (
        sum(row.get("metrics", {}).get("DC_score", 0) for row in comparisons) / len(comparisons)
        if comparisons
        else 0.0
    )
    summary = {
        "stage": "compare",
        "mode": "pool",
        "output_path": output_path,
        "checkpoint_path": checkpoint_path,
        "worker_count": len(key_tags),
        "total_cases": len(comparisons),
        "total_tasks": len(tasks),
        "completed_tasks": completed_tasks,
        "failed_skipped_tasks": failed_skipped_tasks,
        "cooldown_retries": state.cooldown_retries,
        "retry_attempts_total": state.retry_attempts_total,
        "total_l3_calls": state.judge_attempts_total + resumed_final_tasks,
        "resumed_final_tasks": resumed_final_tasks,
        "request_interval_sec": request_interval_sec,
        "task_max_attempts": task_max_attempts,
        "avg_BC": round(avg_bc, 6),
        "avg_BD": round(avg_bd, 6),
        "avg_DC_score": round(avg_dc_score, 6),
    }
    return summary


def run_compare_pool(
    gt_bdi_path: str,
    agent_traces_path: str,
    output_path: str,
    checkpoint_path: str,
    config_list_path: str,
    key_tags: Optional[Sequence[str]] = None,
    key_file_path: Optional[str] = None,
    temperature: float = 0.0,
    l2_threshold: Optional[float] = None,
    l3_range_low: Optional[float] = None,
    l3_range_high: Optional[float] = None,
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
) -> Dict[str, Any]:
    tags = resolve_compare_key_tags(key_tags=key_tags, key_file_path=key_file_path)

    gt_rows = list(iter_jsonl(gt_bdi_path))
    agent_traces = _select_traces(
        list(iter_jsonl(agent_traces_path)),
        limit=limit,
        batch_start=batch_start,
        batch_size=batch_size,
    )
    summary = run_compare_pool_rows(
        gt_rows=gt_rows,
        agent_traces=agent_traces,
        output_path=output_path,
        checkpoint_path=checkpoint_path,
        config_list_path=config_list_path,
        key_tags=tags,
        temperature=temperature,
        l2_threshold=l2_threshold,
        l3_range_low=l3_range_low,
        l3_range_high=l3_range_high,
        request_interval_sec=request_interval_sec,
        task_max_attempts=task_max_attempts,
        retry_cooldown_initial=retry_cooldown_initial,
        retry_cooldown_max=retry_cooldown_max,
        progress_interval=progress_interval,
        emit_progress=emit_progress,
        log_path=log_path,
    )
    summary.update(
        {
            "gt_bdi_path": gt_bdi_path,
            "agent_traces_path": agent_traces_path,
            "config_list_path": config_list_path,
            "key_file_path": key_file_path,
        }
    )
    maybe_write_json(summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BDI compare with an API-key pool.")
    parser.add_argument("--gt-bdi-path", required=True)
    parser.add_argument("--agent-traces-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--config-list-path", required=True)
    parser.add_argument("--key-file-path", default=None)
    parser.add_argument("--key-tag", action="append", default=[])
    parser.add_argument("--summary-path", default=None)
    parser.add_argument("--log-path", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--l2-threshold", type=float, default=None)
    parser.add_argument("--l3-range-low", type=float, default=None)
    parser.add_argument("--l3-range-high", type=float, default=None)
    parser.add_argument("--request-interval", type=float, default=1.0)
    parser.add_argument("--task-max-attempts", type=int, default=5)
    parser.add_argument("--retry-cooldown-initial", type=float, default=30.0)
    parser.add_argument("--retry-cooldown-max", type=float, default=300.0)
    parser.add_argument("--progress-interval", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-start", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    args = parser.parse_args()

    summary = run_compare_pool(
        gt_bdi_path=args.gt_bdi_path,
        agent_traces_path=args.agent_traces_path,
        output_path=args.output_path,
        checkpoint_path=args.checkpoint_path,
        config_list_path=args.config_list_path,
        key_tags=args.key_tag,
        key_file_path=args.key_file_path,
        temperature=args.temperature,
        l2_threshold=args.l2_threshold,
        l3_range_low=args.l3_range_low,
        l3_range_high=args.l3_range_high,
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
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
