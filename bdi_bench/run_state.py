"""Shared run-directory and split-manifest helpers for shell wrappers."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from .io_utils import write_json


STANDARD_RUN_DIRS: List[str] = [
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
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_run_id(value: str | int) -> str:
    text = str(value).strip()
    if not text.isdigit():
        raise ValueError("RUN_ID must be numeric, got '{}'".format(value))
    return "{:03d}".format(int(text))


def next_run_id(runs_root: str) -> str:
    root = Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    max_id = 0
    for child in root.iterdir():
        if child.is_dir() and child.name.isdigit():
            max_id = max(max_id, int(child.name))
    return "{:03d}".format(max_id + 1)


def init_run(
    project_root: str,
    mode: str,
    split_name: str,
    run_id: Optional[str] = None,
    runs_root: Optional[str] = None,
) -> Dict[str, str]:
    project = Path(project_root).resolve()
    root = Path(runs_root).resolve() if runs_root else project / "output" / "runs"
    run_id_norm = normalize_run_id(run_id) if run_id else next_run_id(str(root))
    run_root = root / run_id_norm
    for name in STANDARD_RUN_DIRS:
        (run_root / name).mkdir(parents=True, exist_ok=True)

    manifest_path = run_root / "manifest" / "run_manifest.json"
    manifest = {
        "version": "bdi_run_manifest_v2",
        "run_id": run_id_norm,
        "mode": mode,
        "split_name": split_name,
        "project_root": str(project),
        "run_root": str(run_root),
        "created_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
        "stages": {},
        "artifacts": {},
    }
    write_json(str(manifest_path), manifest)
    return {
        "run_id": run_id_norm,
        "run_root": str(run_root),
        "manifest_path": str(manifest_path),
        "runs_root": str(root),
    }


def load_split_case_ids(split_manifest_path: str, split_name: str) -> List[str]:
    path = Path(split_manifest_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    subsets = data.get("subsets") or data.get("splits") or {}
    split = subsets.get(split_name) or {}
    case_ids = split.get("case_ids") or split.get("ids") or []
    return [str(case_id) for case_id in case_ids]


def write_case_ids_file(output_path: str, case_ids: List[str]) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join("{}\n".format(case_id) for case_id in case_ids), encoding="utf-8")
    return str(path)


def update_stage_manifest(
    manifest_path: str,
    stage_name: str,
    payload: Dict,
) -> Dict:
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    manifest.setdefault("version", "bdi_run_manifest_v2")
    manifest.setdefault("stages", {})
    manifest.setdefault("artifacts", {})
    manifest["updated_at_utc"] = utc_now()
    manifest["stages"][stage_name] = payload
    for key, value in (payload.get("artifacts") or {}).items():
        manifest["artifacts"][key] = value
    write_json(str(path), manifest)
    return manifest


def write_stage_status(
    status_path: str,
    stage_name: str,
    status: str,
    run_id: Optional[str] = None,
    log_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    summary_path: Optional[str] = None,
    message: Optional[str] = None,
) -> Dict:
    payload = {
        "stage": stage_name,
        "status": status,
        "updated_at_utc": utc_now(),
    }
    if run_id:
        payload["run_id"] = run_id
    if log_path:
        payload["log_path"] = os.path.abspath(log_path)
    if output_dir:
        payload["output_dir"] = os.path.abspath(output_dir)
    if summary_path:
        payload["summary_path"] = os.path.abspath(summary_path)
    if message:
        payload["message"] = message
    write_json(status_path, payload)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run-state helpers for shell wrappers.")
    sub = parser.add_subparsers(dest="command", required=True)

    init_parser = sub.add_parser("init-run")
    init_parser.add_argument("--project-root", required=True)
    init_parser.add_argument("--mode", required=True)
    init_parser.add_argument("--split-name", required=True)
    init_parser.add_argument("--run-id")
    init_parser.add_argument("--runs-root")

    ids_parser = sub.add_parser("write-case-ids")
    ids_parser.add_argument("--split-manifest-path", required=True)
    ids_parser.add_argument("--split-name", required=True)
    ids_parser.add_argument("--output-path", required=True)

    status_parser = sub.add_parser("set-stage-status")
    status_parser.add_argument("--manifest-path", required=True)
    status_parser.add_argument("--status-path", required=True)
    status_parser.add_argument("--stage-name", required=True)
    status_parser.add_argument("--status", required=True)
    status_parser.add_argument("--run-id")
    status_parser.add_argument("--log-path")
    status_parser.add_argument("--output-dir")
    status_parser.add_argument("--summary-path")
    status_parser.add_argument("--message")

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "init-run":
        print(
            json.dumps(
                init_run(
                    project_root=args.project_root,
                    mode=args.mode,
                    split_name=args.split_name,
                    run_id=args.run_id,
                    runs_root=args.runs_root,
                ),
                ensure_ascii=False,
            )
        )
        return
    if args.command == "write-case-ids":
        case_ids = load_split_case_ids(args.split_manifest_path, args.split_name)
        print(
            json.dumps(
                {
                    "output_path": write_case_ids_file(args.output_path, case_ids),
                    "case_count": len(case_ids),
                },
                ensure_ascii=False,
            )
        )
        return
    if args.command == "set-stage-status":
        payload = write_stage_status(
            status_path=args.status_path,
            stage_name=args.stage_name,
            status=args.status,
            run_id=args.run_id,
            log_path=args.log_path,
            output_dir=args.output_dir,
            summary_path=args.summary_path,
            message=args.message,
        )
        update_stage_manifest(
            manifest_path=args.manifest_path,
            stage_name=args.stage_name,
            payload=payload,
        )
        print(json.dumps(payload, ensure_ascii=False))
        return
    raise RuntimeError("Unsupported command: {}".format(args.command))


if __name__ == "__main__":
    main()
