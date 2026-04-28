"""Helpers for rendering batch extraction progress from log files."""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional


PROGRESS_LINE_RE = re.compile(r"^(?P<stage>Prepare pairs|Pipeline|LLM Extract):")
COUNT_RE = re.compile(r"\|\s*(?P<current>\d+)/(?P<total>\d+)\s*\[")
CASE_RE = re.compile(r"case=(?P<case_id>[^,\]]+)")
CASE_STAGE_RE = re.compile(r"stage=(?P<case_stage>[^,\]]+)")
TURN_RE = re.compile(r"turn=(?P<turn>\d+)")


@dataclass
class BatchProgress:
    batch_id: str
    tag: str
    status: str
    stage: str
    current: Optional[int]
    total: Optional[int]
    case_id: str = ""
    turn: Optional[int] = None
    log_path: str = ""
    raw_line: str = ""
    updated_at: str = ""


def parse_batch_log(text: str) -> Dict[str, Optional[object]]:
    latest: Dict[str, Optional[object]] = {
        "stage": "Unknown",
        "current": None,
        "total": None,
        "case_id": "",
        "case_stage": "",
        "turn": None,
        "raw_line": "",
    }
    for raw_line in (text or "").splitlines():
        stage_match = PROGRESS_LINE_RE.search(raw_line)
        count_match = COUNT_RE.search(raw_line)
        if not stage_match or not count_match:
            continue
        latest = {
            "stage": stage_match.group("stage"),
            "current": int(count_match.group("current")),
            "total": int(count_match.group("total")),
            "case_id": ((CASE_RE.search(raw_line).group("case_id") if CASE_RE.search(raw_line) else "")).strip(),
            "case_stage": ((CASE_STAGE_RE.search(raw_line).group("case_stage") if CASE_STAGE_RE.search(raw_line) else "")).strip(),
            "turn": int(TURN_RE.search(raw_line).group("turn")) if TURN_RE.search(raw_line) else None,
            "raw_line": raw_line.strip(),
        }
    return latest


def _read_status(path: Path) -> str:
    if not path.exists():
        return "PENDING"
    value = path.read_text(encoding="utf-8").strip().upper()
    return value or "PENDING"


def _format_mtime(path: Path) -> str:
    if not path.exists():
        return "-"
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%H:%M:%S")


def load_batch_progress(rows_path: Path) -> List[BatchProgress]:
    rows: List[BatchProgress] = []
    if not rows_path.exists():
        return rows
    for line in rows_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        batch_id, tag, log_path_str, status_path_str = line.split("\t")
        log_path = Path(log_path_str)
        status_path = Path(status_path_str)
        parsed = parse_batch_log(log_path.read_text(encoding="utf-8") if log_path.exists() else "")
        rows.append(
            BatchProgress(
                batch_id=batch_id,
                tag=tag,
                status=_read_status(status_path),
                stage=str(parsed["stage"] or "Unknown"),
                current=parsed["current"],  # type: ignore[arg-type]
                total=parsed["total"],  # type: ignore[arg-type]
                case_id=str(parsed["case_id"] or ""),
                turn=parsed["turn"],  # type: ignore[arg-type]
                log_path=str(log_path),
                raw_line=str(parsed["raw_line"] or ""),
                updated_at=_format_mtime(log_path),
            )
        )
    return rows


def render_progress_report(run_name: str, rows: Iterable[BatchProgress]) -> str:
    rows = list(rows)
    lines = [
        "==========================================",
        "Agent BDI Batch Progress",
        "==========================================",
        f"Run Name: {run_name}",
        f"Updated:  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "Batch | Status  | Stage        | Progress     | Detail",
        "----- | ------- | ------------ | ------------ | ------------------------------",
    ]
    for row in rows:
        if row.current is not None and row.total is not None:
            percent = int((row.current / row.total) * 100) if row.total else 0
            progress = f"{row.current}/{row.total} ({percent}%)"
        else:
            progress = "-"
        detail_bits = []
        if row.case_id:
            detail_bits.append(f"case={row.case_id}")
        if row.turn is not None:
            detail_bits.append(f"turn={row.turn}")
        detail = ", ".join(detail_bits) if detail_bits else row.updated_at
        lines.append(
            f"{row.batch_id:>5} | {row.status:<7} | {row.stage:<12} | {progress:<12} | {detail}"
        )
    if not rows:
        lines.append("(no batches registered yet)")
    lines.append("")
    lines.append("Logs are still being written to each batch log file.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render batch extraction progress from logs.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--monitor-rows", required=True)
    args = parser.parse_args()

    rows = load_batch_progress(Path(args.monitor_rows))
    print(render_progress_report(args.run_name, rows))


if __name__ == "__main__":
    main()
