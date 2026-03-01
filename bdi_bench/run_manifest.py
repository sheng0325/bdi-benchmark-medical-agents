"""Run manifest helpers for pipeline stage alignment and provenance."""

import os
from datetime import datetime, timezone
from typing import Dict, Optional

from .io_utils import read_json, write_json


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize(path: str) -> str:
    return os.path.abspath(path)


def load_or_init_manifest(path: str) -> Dict:
    if os.path.exists(path):
        data = read_json(path)
        if isinstance(data, dict):
            data.setdefault("version", "bdi_run_manifest_v1")
            data.setdefault("created_at_utc", _utc_now())
            data.setdefault("artifacts", {})
            data.setdefault("steps", {})
            return data
    return {
        "version": "bdi_run_manifest_v1",
        "created_at_utc": _utc_now(),
        "artifacts": {},
        "steps": {},
    }


def update_manifest(path: Optional[str], step: str, step_payload: Dict) -> Optional[Dict]:
    if not path:
        return None
    manifest = load_or_init_manifest(path)
    manifest["updated_at_utc"] = _utc_now()
    manifest["steps"][step] = step_payload
    artifacts = step_payload.get("artifacts") or {}
    if isinstance(artifacts, dict):
        for key, value in artifacts.items():
            if isinstance(value, str) and value:
                manifest["artifacts"][key] = _normalize(value)
            else:
                manifest["artifacts"][key] = value
    write_json(path, manifest)
    return manifest


def assert_manifest_artifact(path: Optional[str], artifact_key: str, actual_path: str) -> None:
    if not path:
        return
    manifest = load_or_init_manifest(path)
    expected = (manifest.get("artifacts") or {}).get(artifact_key)
    if not expected:
        return
    expected_abs = _normalize(str(expected))
    actual_abs = _normalize(actual_path)
    if expected_abs != actual_abs:
        raise ValueError(
            "Run manifest mismatch for '{}': expected '{}', got '{}'".format(
                artifact_key, expected_abs, actual_abs
            )
        )
