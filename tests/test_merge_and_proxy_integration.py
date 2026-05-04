import json
import os
import subprocess
from pathlib import Path

from bdi_bench.gt_extract_pool import run_gt_extract_pool_rows
from bdi_bench.gt_quality_eval import evaluate_gt_quality
from bdi_bench.agent_proxy_eval import evaluate_agent_proxy


ROOT = Path(__file__).resolve().parents[1]
MERGE_SCRIPT = ROOT / "bdi_bench" / "run" / "merge_results.sh"


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_merge_results_orders_proxy_batches_by_original_index(tmp_path: Path):
    batch_root = tmp_path / "judge_batches"
    output_path = tmp_path / "quality_case.jsonl"
    _write_jsonl(
        batch_root / "batch_10" / "quality_case.jsonl",
        [{"case_id": "c10", "stage": "initial", "_original_index": 10, "proxy_score": 0.1}],
    )
    _write_jsonl(
        batch_root / "batch_2" / "quality_case.jsonl",
        [{"case_id": "c2", "stage": "initial", "_original_index": 2, "proxy_score": 0.2}],
    )

    env = dict(os.environ)
    env["BATCH_ROOT"] = str(batch_root)
    env["OUTPUT"] = str(output_path)
    subprocess.run(["bash", str(MERGE_SCRIPT), "quality_case"], check=True, cwd=str(ROOT), env=env)

    rows = _read_jsonl(output_path)
    assert [row["case_id"] for row in rows] == ["c2", "c10"]
    assert "_original_index" not in rows[0]


def test_agent_proxy_case_merge_and_summary_preserve_semantic_order(tmp_path: Path):
    semantic_path = tmp_path / "semantic_case.jsonl"
    verified_path = tmp_path / "verified.jsonl"
    case_output = tmp_path / "agent_proxy_case.jsonl"
    _write_jsonl(
        semantic_path,
        [
            {"case_id": "c10", "stage": "initial", "_original_index": 10, "belief_evaluations": []},
            {"case_id": "c2", "stage": "initial", "_original_index": 2, "belief_evaluations": []},
        ],
    )
    _write_jsonl(verified_path, [])

    evaluate_agent_proxy(
        verified_path=str(verified_path),
        semantic_case_path=str(semantic_path),
        case_output_path=str(case_output),
        summary_output_path=str(tmp_path / "agent_proxy_summary.json"),
    )
    proxy_rows = _read_jsonl(case_output)
    assert {row["case_id"]: row["_original_index"] for row in proxy_rows} == {"c10": 10, "c2": 2}

    batch_root = tmp_path / "agent_proxy_batches"
    _write_jsonl(batch_root / "batch_10" / "agent_proxy_case.jsonl", [proxy_rows[0]])
    _write_jsonl(batch_root / "batch_2" / "agent_proxy_case.jsonl", [proxy_rows[1]])
    merged_path = tmp_path / "merged_agent_proxy_case.jsonl"
    env = dict(os.environ)
    env["BATCH_ROOT"] = str(batch_root)
    env["OUTPUT"] = str(merged_path)
    subprocess.run(["bash", str(MERGE_SCRIPT), "agent_proxy_case"], check=True, cwd=str(ROOT), env=env)

    merged_rows = _read_jsonl(merged_path)
    assert [row["case_id"] for row in merged_rows] == ["c2", "c10"]
    assert "_original_index" not in merged_rows[0]


def test_gt_proxy_consumes_pooled_gt_output_without_batch_files(tmp_path: Path):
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
    cases_path = tmp_path / "bdi_cases.jsonl"
    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "1001",
                "stage": "inital",
                "ground_truth": "Dx",
                "evidence_bank": [{"evidence_id": "ev1", "sentence_text": "Persistent fever."}],
                "gold_goals": ["produce_most_likely_diagnosis"],
            },
            {
                "case_id": "1002",
                "stage": "inital",
                "ground_truth": "Dx",
                "evidence_bank": [{"evidence_id": "ev2", "sentence_text": "Chest pain."}],
                "gold_goals": [],
            },
        ],
    )

    def extractor(case_data, model_cfg, max_beliefs):
        if case_data["case_id"] == "1002":
            return None, {"error_type": "url_error"}
        return (
            {
                "case_id": case_data["case_id"],
                "stage": case_data["stage"],
                "ground_truth": case_data["ground_truth"],
                "gt_beliefs": [
                    {"text": "Persistent fever", "evidence_ids": ["ev1"], "certainty": 1.0}
                ],
                "gt_desires": [{"text": "Identify the most likely diagnosis"}],
                "gt_intentions": [{"intention_label": "hypothesis_generation"}],
                "extract_confidence": 1.0,
                "extraction_meta": {},
            },
            {"error_type": None},
        )

    gt_output = tmp_path / "gt_extract" / "gt_bdi.jsonl"
    gt_summary = run_gt_extract_pool_rows(
        rows=_read_jsonl(cases_path),
        output_path=str(gt_output),
        checkpoint_path=str(tmp_path / "gt_extract" / "gt_extract_tasks.jsonl"),
        config_list_path=str(config_path),
        key_tags=["tag-a"],
        request_interval_sec=0,
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
        extractor=extractor,
    )

    hard_path = tmp_path / "gt_proxy" / "hard_checks.jsonl"
    case_path = tmp_path / "gt_proxy" / "quality_case.jsonl"
    summary_path = tmp_path / "gt_proxy" / "quality_summary.json"
    proxy_summary = evaluate_gt_quality(
        bdi_cases_path=str(cases_path),
        gt_bdi_path=str(gt_output),
        hard_checks_output_path=str(hard_path),
        case_output_path=str(case_path),
        summary_output_path=str(summary_path),
        hard_fail_policy="zero_score",
        judge_mode="rule_only",
    )

    quality_rows = _read_jsonl(case_path)
    assert gt_summary["failed"] == 1
    assert proxy_summary["cases"] == 1
    assert quality_rows[0]["case_id"] == "1001"
    assert quality_rows[0]["_original_index"] == 0
