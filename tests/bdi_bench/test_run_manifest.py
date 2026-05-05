import json

import pytest

from bdi_bench.run_manifest import assert_manifest_artifact, update_manifest


def test_run_manifest_artifact_alignment_check(tmp_path) -> None:
    manifest = tmp_path / "manifest.json"
    extracted = tmp_path / "extracted.jsonl"
    extracted.write_text("", encoding="utf-8")

    update_manifest(
        str(manifest),
        step="extract",
        step_payload={"artifacts": {"extracted_path": str(extracted)}},
    )

    assert_manifest_artifact(str(manifest), "extracted_path", str(extracted))
    with pytest.raises(ValueError):
        assert_manifest_artifact(str(manifest), "extracted_path", str(tmp_path / "other.jsonl"))


def test_run_manifest_update_merges_step_and_artifacts(tmp_path) -> None:
    manifest = tmp_path / "manifest.json"
    update_manifest(
        str(manifest),
        step="convert_cases",
        step_payload={"artifacts": {"cases_path": str(tmp_path / "cases.jsonl")}},
    )
    update_manifest(
        str(manifest),
        step="verify",
        step_payload={"artifacts": {"verified_path": str(tmp_path / "verified.jsonl")}},
    )

    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert "convert_cases" in data["steps"]
    assert "verify" in data["steps"]
    assert data["artifacts"]["cases_path"].endswith("cases.jsonl")
    assert data["artifacts"]["verified_path"].endswith("verified.jsonl")
