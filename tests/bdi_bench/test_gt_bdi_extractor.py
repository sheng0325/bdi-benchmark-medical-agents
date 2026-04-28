import json
from pathlib import Path

from bdi_bench.gt_bdi_extractor import count_selected_gt_rows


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
