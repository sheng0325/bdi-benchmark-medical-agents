import json
import os
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_merge_agent_verified_preserves_turn_level_rows(tmp_path):
    batch_root = tmp_path / "agent_extract"
    output = tmp_path / "merged_verified.jsonl"
    rows = [
        {
            "run_id": "r1",
            "case_id": "c1",
            "stage": "inital",
            "turn_id": 1,
            "speaker_id": "Admin",
            "speaker_role": "admin",
            "_original_index": 1,
        },
        {
            "run_id": "r1",
            "case_id": "c1",
            "stage": "inital",
            "turn_id": 2,
            "speaker_id": "Doctor0",
            "speaker_role": "doctor",
            "_original_index": 2,
        },
        {
            "run_id": "r1",
            "case_id": "c1",
            "stage": "inital",
            "turn_id": 3,
            "speaker_id": "Supervisor",
            "speaker_role": "supervisor",
            "_original_index": 3,
        },
    ]
    _write_jsonl(batch_root / "batch_1" / "bdi_verified_from_output.jsonl", rows[:2])
    _write_jsonl(batch_root / "batch_2" / "bdi_verified_from_output.jsonl", rows[2:])

    env = os.environ.copy()
    env["BATCH_ROOT"] = str(batch_root)
    env["OUTPUT"] = str(output)
    subprocess.run(
        ["bash", "bdi_bench/run/merge_results.sh", "agent_verified"],
        cwd=PROJECT_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    merged = _read_jsonl(output)
    assert [(row["turn_id"], row["speaker_id"]) for row in merged] == [
        (1, "Admin"),
        (2, "Doctor0"),
        (3, "Supervisor"),
    ]
    assert all("_original_index" not in row for row in merged)
