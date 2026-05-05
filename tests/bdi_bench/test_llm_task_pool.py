import json
import threading
from pathlib import Path

from bdi_bench.llm_task_pool import PoolTask, run_task_pool


def _config_list(path: Path, tags=("tag-a", "tag-b")) -> Path:
    payload = [
        {
            "model": "demo-model",
            "base_url": "https://example.com",
            "api_key": "demo-key",
            "tags": [tag],
        }
        for tag in tags
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_task_pool_retries_failed_task_without_blocking_ready_tasks(tmp_path: Path):
    checkpoint_path = tmp_path / "checkpoint.jsonl"
    config_path = _config_list(tmp_path / "config_list.json", tags=("tag-a",))
    calls = []
    failed_once = set()

    tasks = [
        PoolTask(task_id="slow-once", payload={"value": 1}),
        PoolTask(task_id="ready-next", payload={"value": 2}),
    ]

    def worker(task, model_cfg, key_tag, attempt):
        calls.append(task.task_id)
        if task.task_id == "slow-once" and task.task_id not in failed_once:
            failed_once.add(task.task_id)
            return None, {"error_type": "url_error"}
        return {"value": task.payload["value"], "attempt": attempt}, {"error_type": None}

    summary = run_task_pool(
        tasks=tasks,
        checkpoint_path=str(checkpoint_path),
        key_tags=["tag-a"],
        config_list_path=str(config_path),
        worker_func=worker,
        request_interval_sec=0,
        task_max_attempts=2,
        retry_cooldown_initial=0.01,
        retry_cooldown_max=0.01,
        progress_interval=0,
        emit_progress=False,
    )

    assert calls == ["slow-once", "ready-next", "slow-once"]
    assert summary.completed == 2
    assert summary.failed == 0
    assert summary.cooldown_retries == 1


def test_task_pool_resumes_checkpoint_without_duplicate_requests(tmp_path: Path):
    checkpoint_path = tmp_path / "checkpoint.jsonl"
    config_path = _config_list(tmp_path / "config_list.json")
    tasks = [PoolTask(task_id="done", payload={})]

    def worker(task, model_cfg, key_tag, attempt):
        return {"ok": True}, {"error_type": None}

    first = run_task_pool(
        tasks=tasks,
        checkpoint_path=str(checkpoint_path),
        key_tags=["tag-a", "tag-b"],
        config_list_path=str(config_path),
        worker_func=worker,
        request_interval_sec=0,
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
    )

    def fail_if_called(task, model_cfg, key_tag, attempt):
        raise AssertionError("checkpointed task should not run again")

    second = run_task_pool(
        tasks=tasks,
        checkpoint_path=str(checkpoint_path),
        key_tags=["tag-a", "tag-b"],
        config_list_path=str(config_path),
        worker_func=fail_if_called,
        request_interval_sec=0,
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
    )

    assert first.completed == 1
    assert second.completed == 1
    assert second.resumed_final_tasks == 1


def test_task_pool_uses_all_configured_key_tags_as_workers(tmp_path: Path):
    tags = ["tag-{:03d}".format(i) for i in range(1, 401)]
    config_path = _config_list(tmp_path / "config_list.json", tags=tags)
    checkpoint_path = tmp_path / "checkpoint.jsonl"
    seen_keys = set()
    lock = threading.Lock()
    tasks = [PoolTask(task_id="task-{}".format(i), payload={}) for i in range(12)]

    def worker(task, model_cfg, key_tag, attempt):
        with lock:
            seen_keys.add(key_tag)
        return {"task_id": task.task_id}, {"error_type": None}

    summary = run_task_pool(
        tasks=tasks,
        checkpoint_path=str(checkpoint_path),
        key_tags=tags,
        config_list_path=str(config_path),
        worker_func=worker,
        request_interval_sec=0,
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
    )

    assert summary.worker_count == 400
    assert seen_keys
    assert len(seen_keys) <= 400
    assert summary.completed == len(tasks)


def test_task_pool_disables_inner_retry_logging_for_workers(tmp_path: Path):
    checkpoint_path = tmp_path / "checkpoint.jsonl"
    config_path = _config_list(tmp_path / "config_list.json", tags=("tag-a",))
    seen_log_flags = []
    tasks = [PoolTask(task_id="task-1", payload={})]

    def worker(task, model_cfg, key_tag, attempt):
        seen_log_flags.append(model_cfg.log_retries)
        return {"ok": True}, {"error_type": None}

    run_task_pool(
        tasks=tasks,
        checkpoint_path=str(checkpoint_path),
        key_tags=["tag-a"],
        config_list_path=str(config_path),
        worker_func=worker,
        request_interval_sec=0,
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
    )

    assert seen_log_flags == [False]


def test_task_pool_can_raise_when_any_task_is_failed_skipped(tmp_path: Path):
    checkpoint_path = tmp_path / "checkpoint.jsonl"
    config_path = _config_list(tmp_path / "config_list.json", tags=("tag-a",))
    tasks = [PoolTask(task_id="task-1", payload={})]

    def worker(task, model_cfg, key_tag, attempt):
        return None, {"error_type": "url_error"}

    try:
        run_task_pool(
            tasks=tasks,
            checkpoint_path=str(checkpoint_path),
            key_tags=["tag-a"],
            config_list_path=str(config_path),
            worker_func=worker,
            request_interval_sec=0,
            task_max_attempts=1,
            retry_cooldown_initial=0,
            retry_cooldown_max=0,
            progress_interval=0,
            emit_progress=False,
            fail_on_failed_tasks=True,
        )
    except RuntimeError as exc:
        assert "failed_skipped=1" in str(exc)
    else:
        raise AssertionError("pool should fail when tasks are skipped after all attempts")
