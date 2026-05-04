import json
from pathlib import Path

import pytest

from bdi_bench.run_state import (
    init_run,
    load_split_case_ids,
    next_run_id,
    normalize_run_id,
)
from bdi_bench.run_progress import parse_tqdm_progress, render_run_progress
from bdi_bench.run_progress import parse_llm_pool_progress


def test_normalize_run_id_zero_pads_numeric_values():
    assert normalize_run_id("3") == "003"
    assert normalize_run_id("003") == "003"


def test_normalize_run_id_rejects_non_numeric_values():
    with pytest.raises(ValueError):
        normalize_run_id("run-3")


def test_next_run_id_picks_next_numeric_directory(tmp_path: Path):
    (tmp_path / "001").mkdir()
    (tmp_path / "009").mkdir()
    (tmp_path / "notes").mkdir()

    assert next_run_id(str(tmp_path)) == "010"


def test_init_run_creates_standard_layout_and_manifest(tmp_path: Path):
    run_info = init_run(
        project_root=str(tmp_path),
        mode="proxy",
        split_name="pilot",
        run_id="7",
    )

    assert run_info["run_id"] == "007"
    run_root = Path(run_info["run_root"])
    assert run_root.exists()
    for name in [
        "manifest",
        "logs",
        "status",
        "gt_extract",
        "gt_proxy",
        "agent_extract",
        "agent_proxy",
        "compare",
        "metrics",
        "benchmark_summary",
    ]:
        assert (run_root / name).is_dir()

    manifest = json.loads(Path(run_info["manifest_path"]).read_text())
    assert manifest["run_id"] == "007"
    assert manifest["mode"] == "proxy"
    assert manifest["split_name"] == "pilot"


def test_load_split_case_ids_reads_subset_members_from_manifest(tmp_path: Path):
    split_manifest = tmp_path / "split.json"
    split_manifest.write_text(
        json.dumps(
            {
                "subsets": {
                    "pilot": {
                        "case_ids": ["1001", "1002", "1003"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    assert load_split_case_ids(str(split_manifest), "pilot") == [
        "1001",
        "1002",
        "1003",
    ]


def test_parse_tqdm_progress_extracts_latest_case_turn_progress():
    text = """
Extracting GT BDI:  20%|██        | 6/30 [00:20<01:00,  2.50case/s, case=33455599, stage=inital]
LLM Extract:   1%|▏         | 6/473 [05:33<7:41:47, 59.33s/turn, case=33455599, stage=inital, turn=2]
""".strip()

    parsed = parse_tqdm_progress(text)

    assert parsed["label"] == "LLM Extract"
    assert parsed["current"] == 6
    assert parsed["total"] == 473
    assert parsed["case_id"] == "33455599"
    assert parsed["turn"] == 2
    assert parsed["eta_seconds"] == 27707


def test_render_run_progress_shows_stage_status_and_progress(tmp_path: Path):
    run_root = tmp_path / "runs" / "001"
    (run_root / "status").mkdir(parents=True)
    (run_root / "logs").mkdir()
    log_path = run_root / "logs" / "gt_extract.log"
    log_path.write_text(
        "Extracting GT BDI:  20%|██        | 6/30 [00:20<01:00,  2.50case/s, case=33455599, stage=inital]\n",
        encoding="utf-8",
    )
    status_path = run_root / "status" / "gt_extract.json"
    status_path.write_text(
        json.dumps(
            {
                "stage": "gt_extract",
                "status": "RUNNING",
                "log_path": str(log_path),
                "output_dir": str(run_root / "gt_extract"),
            }
        ),
        encoding="utf-8",
    )

    rendered = render_run_progress(
        run_root=str(run_root),
        run_id="001",
        mode="proxy",
        split_name="pilot",
        stage_order=["gt_extract", "gt_proxy"],
    )

    assert "Run ID: 001" in rendered
    assert "gt_extract" in rendered
    assert "RUNNING" in rendered
    assert "6/30" in rendered
    assert "33455599" in rendered


def test_render_run_progress_falls_back_to_status_message(tmp_path: Path):
    run_root = tmp_path / "runs" / "001"
    (run_root / "status").mkdir(parents=True)
    status_path = run_root / "status" / "gt_extract.json"
    status_path.write_text(
        json.dumps(
            {
                "stage": "gt_extract",
                "status": "RUNNING",
                "message": "parallel workers=2",
                "output_dir": str(run_root / "gt_extract"),
            }
        ),
        encoding="utf-8",
    )

    rendered = render_run_progress(
        run_root=str(run_root),
        run_id="001",
        mode="proxy",
        split_name="pilot",
        stage_order=["gt_extract"],
    )

    assert "parallel workers=2" in rendered


def test_render_run_progress_aggregates_parallel_batch_logs(tmp_path: Path):
    run_root = tmp_path / "runs" / "001"
    logs_dir = run_root / "logs" / "gt_extract"
    status_dir = run_root / "status"
    logs_dir.mkdir(parents=True)
    status_dir.mkdir(parents=True)

    (logs_dir / "batch_1.log").write_text(
        "Extracting GT BDI:  50%|█████     | 10/20 [00:10<00:10,  1.00case/s, case=111, stage=inital]\n",
        encoding="utf-8",
    )
    (logs_dir / "batch_2.log").write_text(
        "Extracting GT BDI:  25%|██▌       | 5/20 [00:10<00:30,  0.50case/s, case=222, stage=inital]\n",
        encoding="utf-8",
    )
    (run_root / "logs" / "gt_extract.log").write_text("parallel workers=2\n", encoding="utf-8")
    (status_dir / "gt_extract.json").write_text(
        json.dumps(
            {
                "stage": "gt_extract",
                "status": "RUNNING",
                "message": "parallel workers=2",
                "log_path": str(run_root / "logs" / "gt_extract.log"),
                "output_dir": str(run_root / "gt_extract"),
            }
        ),
        encoding="utf-8",
    )

    rendered = render_run_progress(
        run_root=str(run_root),
        run_id="001",
        mode="proxy",
        split_name="pilot",
        stage_order=["gt_extract"],
    )

    assert "15/40" in rendered
    assert "workers=2" in rendered
    assert "00:30" in rendered


def test_render_run_progress_reads_llm_pool_progress_from_main_log(tmp_path: Path):
    run_root = tmp_path / "runs" / "001"
    status_dir = run_root / "status"
    logs_dir = run_root / "logs"
    status_dir.mkdir(parents=True)
    logs_dir.mkdir(parents=True)
    log_path = logs_dir / "gt_extract.log"
    pool_message = (
        "LLM pool: workers=302/400 done=559/604 ready=41 cooldown=4 "
        "failed_skipped=0 retries=18 attempts=577 rate=31.5/min eta=1.4m"
    )
    log_path.write_text(
        "\n".join(
            [
                "starting pooled gt extract",
                json.dumps({"event": "progress_text", "message": pool_message, "time": 1.0}),
            ]
        ),
        encoding="utf-8",
    )
    (status_dir / "gt_extract.json").write_text(
        json.dumps(
            {
                "stage": "gt_extract",
                "status": "RUNNING",
                "message": "pool workers=400",
                "log_path": str(log_path),
                "output_dir": str(run_root / "gt_extract"),
            }
        ),
        encoding="utf-8",
    )

    rendered = render_run_progress(
        run_root=str(run_root),
        run_id="001",
        mode="proxy",
        split_name="pilot",
        stage_order=["gt_extract"],
    )

    assert "559/604" in rendered
    assert "01:24" in rendered
    assert "workers=302/400" in rendered
    assert "ready=41" in rendered
    assert "cooldown=4" in rendered
    assert "retries=18" in rendered


def test_parse_llm_pool_progress_ignores_malformed_json_eta():
    text = json.dumps(
        {
            "event": "progress_text",
            "message": 'LLM pool: workers=0/500 done=0/302 ready=0 cooldown=302 failed_skipped=0 retries=906 attempts=906 rate=0.0/min eta=-",',
        }
    )

    parsed = parse_llm_pool_progress(text)

    assert parsed is not None
    assert parsed["current"] == 0
    assert parsed["total"] == 302
    assert parsed["eta_seconds"] is None


def test_render_run_progress_aggregates_repeatability_nested_progress_and_eta(tmp_path: Path):
    run_root = tmp_path / "runs" / "001"
    repeat_root = run_root / "gt_proxy" / "repeat_runs"
    status_dir = run_root / "status"
    logs_dir = run_root / "logs"
    status_dir.mkdir(parents=True)
    logs_dir.mkdir(parents=True)
    (repeat_root / "repeat_1").mkdir(parents=True)
    (repeat_root / "repeat_1" / "gt_bdi.jsonl").write_text('{"case_id":"1"}\n{"case_id":"2"}\n', encoding="utf-8")
    repeat2_logs = repeat_root / "repeat_2" / "logs"
    repeat2_logs.mkdir(parents=True)
    (repeat2_logs / "batch_1.log").write_text(
        "Extracting GT BDI:  50%|█████     | 1/2 [00:10<00:10,  1.00case/s, case=111, stage=inital]\n",
        encoding="utf-8",
    )
    (repeat2_logs / "batch_2.log").write_text(
        "Extracting GT BDI:  50%|█████     | 1/2 [00:08<00:12,  1.00case/s, case=222, stage=inital]\n",
        encoding="utf-8",
    )
    repeat_log = logs_dir / "repeatability.log"
    repeat_case_ids = run_root / "manifest" / "pilot_case_ids.txt"
    repeat_case_ids.parent.mkdir(parents=True, exist_ok=True)
    repeat_case_ids.write_text("1001\n1002\n", encoding="utf-8")
    repeat_log.write_text(
        "\n".join(
            [
                "Repeat K:          3",
                f"Repeat Case IDs:   {repeat_case_ids}",
                "--- Repeat 1/3 ---",
                "--- Repeat 2/3 ---",
            ]
        ),
        encoding="utf-8",
    )
    (status_dir / "repeatability.json").write_text(
        json.dumps(
            {
                "stage": "repeatability",
                "status": "RUNNING",
                "log_path": str(repeat_log),
                "output_dir": str(run_root / "gt_proxy"),
            }
        ),
        encoding="utf-8",
    )

    rendered = render_run_progress(
        run_root=str(run_root),
        run_id="001",
        mode="proxy",
        split_name="pilot",
        stage_order=["repeatability"],
    )

    assert "6/6" not in rendered
    assert "4/6" in rendered
    assert "repeat 2/3" in rendered
    assert "workers=2" in rendered
    assert "00:32" in rendered
