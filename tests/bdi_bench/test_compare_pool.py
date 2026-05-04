import json
from pathlib import Path

import pytest

from bdi_bench.compare_pool import (
    build_compare_pool_inputs,
    load_compare_key_tags,
    resolve_compare_key_tags,
    run_compare_pool_rows,
)


def _gt_row() -> dict:
    return {
        "case_id": "c1",
        "stage": "inital",
        "ground_truth": "Dx",
        "gt_beliefs": [
            {"text": "Persistent fever", "evidence_ids": ["ev1"]},
            {"text": "High CRP", "evidence_ids": ["ev2"]},
        ],
        "gt_desires": [{"text": "Order blood cultures", "desire_type": "test"}],
        "gt_intentions": [{"intention_label": "frame_problem"}],
    }


def _agent_trace() -> dict:
    return {
        "case_id": "c1",
        "stage": "inital",
        "_original_index": 7,
        "turns": [
            {
                "turn_id": 2,
                "sender_id": "Doctor0",
                "sender_role": "doctor",
                "content": """```json
{"Most Likely Diagnosis": "Dx variant"}
```""",
                "bdi_state": {
                    "beliefs_supported": [
                        {"belief_id": "b1", "text": "Persistent fever", "evidence_ids": ["ev1"]},
                        {"belief_id": "b2", "text": "Normal appetite", "evidence_ids": ["ev3"]},
                    ],
                    "desires": [{"desire_id": "d1", "text": "Order blood cultures"}],
                    "intention_label": "frame_problem",
                },
            }
        ],
    }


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


def test_load_compare_key_tags_ignores_comments_and_deduplicates(tmp_path: Path):
    key_file = tmp_path / "keys.txt"
    key_file.write_text(
        "\n# compare keys\n tag-a \n tag-b # inline note\n tag-a\n\n",
        encoding="utf-8",
    )

    assert load_compare_key_tags(str(key_file)) == ["tag-a", "tag-b"]


def test_resolve_compare_key_tags_prefers_explicit_tags_over_file(tmp_path: Path):
    missing_file = tmp_path / "missing.txt"

    assert resolve_compare_key_tags(["tag-a", "tag-b", "tag-a"], str(missing_file)) == [
        "tag-a",
        "tag-b",
    ]


def test_build_compare_pool_inputs_counts_pair_tasks():
    case_inputs, tasks = build_compare_pool_inputs([_gt_row()], [_agent_trace()])

    assert len(case_inputs) == 1
    assert len(tasks) == 6
    assert [task.kind for task in tasks].count("belief") == 4
    assert [task.kind for task in tasks].count("desire") == 1
    assert [task.kind for task in tasks].count("diagnosis") == 1
    assert tasks[0].task_id == "c1|inital|belief|0|0"


def test_compare_pool_matches_full_volume_successfully(tmp_path: Path):
    output_path = tmp_path / "comparison.jsonl"
    checkpoint_path = tmp_path / "judge_results.jsonl"
    config_path = _config_list(tmp_path / "config_list.json")

    def judge(task, model_cfg, key_tag, attempt):
        if task.kind == "diagnosis":
            return 5, {"error_type": None}
        if task.gt_text == task.agent_text:
            return 5, {"error_type": None}
        return 1, {"error_type": None}

    summary = run_compare_pool_rows(
        gt_rows=[_gt_row()],
        agent_traces=[_agent_trace()],
        output_path=str(output_path),
        checkpoint_path=str(checkpoint_path),
        config_list_path=str(config_path),
        key_tags=["tag-a", "tag-b"],
        judge_func=judge,
        request_interval_sec=0,
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
    )

    row = json.loads(output_path.read_text(encoding="utf-8").splitlines()[0])
    assert summary["total_tasks"] == 6
    assert summary["completed_tasks"] == 6
    assert summary["failed_skipped_tasks"] == 0
    assert row["_original_index"] == 7
    assert row["metrics"]["BC"] == pytest.approx(0.5)
    assert row["metrics"]["BD"] == pytest.approx(1.0)
    assert row["metrics"]["DC_score"] == pytest.approx(1.0)
    assert row["diagnosis_comparison"]["match_score"] == 5
    assert row["l3_calls_total"] == 6


def test_compare_pool_cooldown_retry_does_not_block_ready_tasks(tmp_path: Path):
    output_path = tmp_path / "comparison.jsonl"
    checkpoint_path = tmp_path / "judge_results.jsonl"
    config_path = _config_list(tmp_path / "config_list.json", tags=("tag-a",))
    call_order = []
    failed_once = set()

    def judge(task, model_cfg, key_tag, attempt):
        call_order.append(task.task_id)
        if task.task_id.endswith("belief|0|0") and task.task_id not in failed_once:
            failed_once.add(task.task_id)
            return None, {"error_type": "http_error_429"}
        return 5, {"error_type": None}

    summary = run_compare_pool_rows(
        gt_rows=[_gt_row()],
        agent_traces=[_agent_trace()],
        output_path=str(output_path),
        checkpoint_path=str(checkpoint_path),
        config_list_path=str(config_path),
        key_tags=["tag-a"],
        judge_func=judge,
        request_interval_sec=0,
        task_max_attempts=2,
        retry_cooldown_initial=0.01,
        retry_cooldown_max=0.01,
        progress_interval=0,
        emit_progress=False,
    )

    assert summary["completed_tasks"] == 6
    assert summary["cooldown_retries"] == 1
    assert call_order[0].endswith("belief|0|0")
    assert call_order[1].endswith("belief|0|1")
    assert call_order[-1].endswith("belief|0|0")


def test_compare_pool_disables_inner_llm_retries_for_pool_tasks(tmp_path: Path):
    output_path = tmp_path / "comparison.jsonl"
    checkpoint_path = tmp_path / "judge_results.jsonl"
    config_path = _config_list(tmp_path / "config_list.json", tags=("tag-a",))
    seen_max_retries = []
    seen_log_flags = []

    def judge(task, model_cfg, key_tag, attempt):
        seen_max_retries.append(model_cfg.max_retries)
        seen_log_flags.append(model_cfg.log_retries)
        return 5, {"error_type": None}

    summary = run_compare_pool_rows(
        gt_rows=[_gt_row()],
        agent_traces=[_agent_trace()],
        output_path=str(output_path),
        checkpoint_path=str(checkpoint_path),
        config_list_path=str(config_path),
        key_tags=["tag-a"],
        judge_func=judge,
        request_interval_sec=0,
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
    )

    assert summary["completed_tasks"] == 6
    assert seen_max_retries == [0, 0, 0, 0, 0, 0]
    assert seen_log_flags == [False, False, False, False, False, False]


def test_compare_pool_skips_after_max_attempts(tmp_path: Path):
    output_path = tmp_path / "comparison.jsonl"
    checkpoint_path = tmp_path / "judge_results.jsonl"
    config_path = _config_list(tmp_path / "config_list.json", tags=("tag-a",))

    gt = _gt_row()
    gt["gt_beliefs"] = gt["gt_beliefs"][:1]
    gt["gt_desires"] = []
    trace = _agent_trace()
    trace["turns"][0]["bdi_state"]["beliefs_supported"] = trace["turns"][0]["bdi_state"][
        "beliefs_supported"
    ][:1]
    trace["turns"][0]["bdi_state"]["desires"] = []
    trace["turns"][0]["content"] = """```json
{"Most Likely Diagnosis": "Dx"}
```"""

    def judge(task, model_cfg, key_tag, attempt):
        return None, {"error_type": "timeout"}

    summary = run_compare_pool_rows(
        gt_rows=[gt],
        agent_traces=[trace],
        output_path=str(output_path),
        checkpoint_path=str(checkpoint_path),
        config_list_path=str(config_path),
        key_tags=["tag-a"],
        judge_func=judge,
        request_interval_sec=0,
        task_max_attempts=2,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
    )

    row = json.loads(output_path.read_text(encoding="utf-8").splitlines()[0])
    checkpoint_rows = [
        json.loads(line)
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert summary["failed_skipped_tasks"] == 1
    assert checkpoint_rows[-1]["status"] == "failed_skipped"
    assert row["metrics"]["BC"] == pytest.approx(0.0)


def test_compare_pool_resumes_from_checkpoint_without_duplicate_requests(tmp_path: Path):
    output_path = tmp_path / "comparison.jsonl"
    checkpoint_path = tmp_path / "judge_results.jsonl"
    config_path = _config_list(tmp_path / "config_list.json")

    def judge(task, model_cfg, key_tag, attempt):
        return 5, {"error_type": None}

    first_summary = run_compare_pool_rows(
        gt_rows=[_gt_row()],
        agent_traces=[_agent_trace()],
        output_path=str(output_path),
        checkpoint_path=str(checkpoint_path),
        config_list_path=str(config_path),
        key_tags=["tag-a", "tag-b"],
        judge_func=judge,
        request_interval_sec=0,
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
    )

    def fail_if_called(task, model_cfg, key_tag, attempt):
        raise AssertionError("checkpointed task should not be requested again")

    second_summary = run_compare_pool_rows(
        gt_rows=[_gt_row()],
        agent_traces=[_agent_trace()],
        output_path=str(output_path),
        checkpoint_path=str(checkpoint_path),
        config_list_path=str(config_path),
        key_tags=["tag-a", "tag-b"],
        judge_func=fail_if_called,
        request_interval_sec=0,
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
    )

    assert first_summary["completed_tasks"] == 6
    assert second_summary["resumed_final_tasks"] == 6
    assert second_summary["completed_tasks"] == 6


def test_compare_pool_uses_diagnosis_llm_score_for_partial_credit(tmp_path: Path):
    output_path = tmp_path / "comparison.jsonl"
    checkpoint_path = tmp_path / "judge_results.jsonl"
    config_path = _config_list(tmp_path / "config_list.json", tags=("tag-a",))

    trace = _agent_trace()
    trace["turns"][0]["content"] = """```json
{"Most Likely Diagnosis": "Retinal hemangioblastomas suspicious for VHL disease"}
```"""
    gt = _gt_row()
    gt["ground_truth"] = "Von Hippel-Lindau disease"
    gt["gt_beliefs"] = []
    gt["gt_desires"] = []

    def judge(task, model_cfg, key_tag, attempt):
        assert task.kind == "diagnosis"
        assert task.gt_text == "Von Hippel-Lindau disease"
        assert "VHL disease" in task.agent_text
        return 4, {"error_type": None}

    summary = run_compare_pool_rows(
        gt_rows=[gt],
        agent_traces=[trace],
        output_path=str(output_path),
        checkpoint_path=str(checkpoint_path),
        config_list_path=str(config_path),
        key_tags=["tag-a"],
        judge_func=judge,
        request_interval_sec=0,
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
    )

    row = json.loads(output_path.read_text(encoding="utf-8").splitlines()[0])
    assert summary["total_tasks"] == 1
    assert row["diagnosis_comparison"] == {
        "ground_truth": "Von Hippel-Lindau disease",
        "final_diagnosis_candidate": "Retinal hemangioblastomas suspicious for VHL disease",
        "candidate_source": "turn:2:json:Most Likely Diagnosis",
        "match_score": 4,
        "match_method": "llm_semantic_pool",
        "matched": True,
        "l3_calls": 1,
    }
    assert row["metrics"]["DC_score"] == pytest.approx(0.8)
