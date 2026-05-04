import json
import time
from pathlib import Path

from bdi_bench.gt_bdi_extractor import count_selected_gt_rows
from bdi_bench.gt_extract_pool import run_gt_extract_pool_rows


def _write_jsonl(path: Path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_count_selected_gt_rows_counts_stage_records_and_filters_case_ids(tmp_path: Path):
    cases_path = tmp_path / "bdi_cases.jsonl"
    _write_jsonl(
        cases_path,
        [
            {"case_id": "1001", "stage": "inital"},
            {"case_id": "1001", "stage": "follow_up"},
            {"case_id": "1002", "stage": "inital"},
            {"case_id": "1002", "stage": "follow_up"},
            {"case_id": "1003", "stage": "inital"},
        ],
    )

    assert count_selected_gt_rows(str(cases_path)) == 5
    assert count_selected_gt_rows(str(cases_path), case_ids=["1001", "1002"]) == 4


def test_gt_extract_pool_writes_main_output_and_records_failed_tasks(tmp_path: Path):
    config_path = tmp_path / "config_list.json"
    config_path.write_text(
        json.dumps(
            [
                {
                    "model": "demo-model",
                    "base_url": "https://example.com",
                    "api_key": "demo-key",
                    "tags": ["tag-a"],
                }
            ]
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "gt_bdi.jsonl"
    checkpoint_path = tmp_path / "gt_extract_tasks.jsonl"

    rows = [
        {
            "case_id": "1001",
            "stage": "inital",
            "ground_truth": "Dx",
            "input_sections": {},
            "evidence_bank": [],
            "gold_goals": [],
        },
        {
            "case_id": "1002",
            "stage": "inital",
            "ground_truth": "Dx",
            "input_sections": {},
            "evidence_bank": [],
            "gold_goals": [],
        },
    ]

    def extractor(case_data, model_cfg, max_beliefs):
        if case_data["case_id"] == "1002":
            return None, {"error_type": "json_parse_failed"}
        return (
            {
                "case_id": case_data["case_id"],
                "stage": case_data["stage"],
                "ground_truth": case_data["ground_truth"],
                "gt_beliefs": [{"text": "fever"}],
                "gt_desires": [],
                "gt_intentions": [],
                "extract_confidence": 1.0,
                "extraction_meta": {"ok": True},
            },
            {"error_type": None},
        )

    summary = run_gt_extract_pool_rows(
        rows=rows,
        output_path=str(output_path),
        checkpoint_path=str(checkpoint_path),
        config_list_path=str(config_path),
        key_tags=["tag-a"],
        max_beliefs=30,
        temperature=0.0,
        max_output_tokens=2000,
        request_interval_sec=0,
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
        extractor=extractor,
    )

    written_rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert summary["extracted"] == 1
    assert summary["failed"] == 1
    assert summary["failed_tasks"][0]["task_id"] == "1002|inital"
    assert written_rows[0]["case_id"] == "1001"
    assert written_rows[0]["_original_index"] == 0


def test_gt_extract_pool_keeps_output_order_by_original_index(tmp_path: Path):
    config_path = tmp_path / "config_list.json"
    config_path.write_text(
        json.dumps(
            [
                {
                    "model": "demo-model",
                    "base_url": "https://example.com",
                    "api_key": "demo-key",
                    "tags": ["tag-a"],
                },
                {
                    "model": "demo-model",
                    "base_url": "https://example.com",
                    "api_key": "demo-key",
                    "tags": ["tag-b"],
                },
            ]
        ),
        encoding="utf-8",
    )
    rows = [
        {"case_id": "1001", "stage": "inital", "ground_truth": "Dx"},
        {"case_id": "1002", "stage": "inital", "ground_truth": "Dx"},
        {"case_id": "1003", "stage": "inital", "ground_truth": "Dx"},
    ]

    def extractor(case_data, model_cfg, max_beliefs):
        if case_data["case_id"] == "1001":
            time.sleep(0.02)
        return (
            {
                "case_id": case_data["case_id"],
                "stage": case_data["stage"],
                "ground_truth": case_data["ground_truth"],
                "gt_beliefs": [],
                "gt_desires": [],
                "gt_intentions": [],
                "extract_confidence": 1.0,
                "extraction_meta": {},
            },
            {"error_type": None},
        )

    run_gt_extract_pool_rows(
        rows=rows,
        output_path=str(tmp_path / "gt_bdi.jsonl"),
        checkpoint_path=str(tmp_path / "gt_extract_tasks.jsonl"),
        config_list_path=str(config_path),
        key_tags=["tag-a", "tag-b"],
        request_interval_sec=0,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
        extractor=extractor,
    )

    written_case_ids = [
        json.loads(line)["case_id"]
        for line in (tmp_path / "gt_bdi.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert written_case_ids == ["1001", "1002", "1003"]
