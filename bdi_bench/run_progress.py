"""Terminal progress rendering for sequential benchmark runs."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple


TQDM_RE = re.compile(
    r"^(?P<label>[^:\n]+):\s*(?P<percent>\d+)%\|.*?\|\s*(?P<current>\d+)/(?P<total>\d+)"
)
TIME_RE = re.compile(r"\[(?P<elapsed>\d+:\d{2}(?::\d{2})?)<(?P<remaining>\d+:\d{2}(?::\d{2})?)")
CASE_RE = re.compile(r"case=(?P<case_id>[^,\]]+)")
TURN_RE = re.compile(r"turn=(?P<turn>\d+)")
LLM_POOL_RE = re.compile(
    r"LLM pool:\s+workers=(?P<active_workers>\d+)/(?P<worker_count>\d+)\s+"
    r"done=(?P<current>\d+)/(?P<total>\d+)\s+"
    r"ready=(?P<ready>\d+)\s+cooldown=(?P<cooldown>\d+)\s+"
    r"failed_skipped=(?P<failed_skipped>\d+)\s+retries=(?P<retries>\d+)\s+"
    r"attempts=(?P<attempts>\d+)\s+rate=(?P<rate>[0-9.]+)/min\s+eta=(?P<eta>\S+)"
)


def _parse_clock_duration(text: str) -> Optional[int]:
    if not text:
        return None
    try:
        parts = [int(part) for part in text.split(":")]
    except ValueError:
        return None
    if len(parts) == 2:
        minutes, seconds = parts
        return minutes * 60 + seconds
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return hours * 3600 + minutes * 60 + seconds
    return None


def _parse_pool_eta(text: str) -> Optional[int]:
    value = (text or "").strip()
    if not value or value == "-":
        return None
    suffix = value[-1].lower()
    if suffix in {"s", "m", "h"}:
        try:
            amount = float(value[:-1])
        except ValueError:
            return None
        if suffix == "s":
            return int(amount)
        if suffix == "m":
            return int(amount * 60)
        return int(amount * 3600)
    return _parse_clock_duration(value)


def _format_seconds(value: Optional[int]) -> str:
    if value is None:
        return "-"
    total = max(int(value), 0)
    hours = total // 3600
    minutes = (total % 3600) // 60
    seconds = total % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _parse_iso_utc(value: str) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_tqdm_progress(text: str) -> Dict[str, Optional[object]]:
    latest: Dict[str, Optional[object]] = {
        "label": None,
        "current": None,
        "total": None,
        "percent": None,
        "case_id": "",
        "turn": None,
        "elapsed_seconds": None,
        "eta_seconds": None,
    }
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        match = TQDM_RE.search(line)
        if not match:
            continue
        time_match = TIME_RE.search(line)
        latest = {
            "label": match.group("label").strip(),
            "current": int(match.group("current")),
            "total": int(match.group("total")),
            "percent": int(match.group("percent")),
            "case_id": (CASE_RE.search(line).group("case_id").strip() if CASE_RE.search(line) else ""),
            "turn": int(TURN_RE.search(line).group("turn")) if TURN_RE.search(line) else None,
            "elapsed_seconds": _parse_clock_duration(time_match.group("elapsed")) if time_match else None,
            "eta_seconds": _parse_clock_duration(time_match.group("remaining")) if time_match else None,
        }
    return latest


def parse_llm_pool_progress(text: str) -> Optional[Dict[str, object]]:
    latest: Optional[Dict[str, object]] = None
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            event = None
        if isinstance(event, dict) and event.get("event") == "progress_text":
            line = str(event.get("message") or "")
        match = LLM_POOL_RE.search(line)
        if not match:
            continue
        latest = {
            "current": int(match.group("current")),
            "total": int(match.group("total")),
            "active_workers": int(match.group("active_workers")),
            "worker_count": int(match.group("worker_count")),
            "case_id": "",
            "label": "pool",
            "eta_seconds": _parse_pool_eta(match.group("eta")),
            "ready": int(match.group("ready")),
            "cooldown": int(match.group("cooldown")),
            "failed_skipped": int(match.group("failed_skipped")),
            "retries": int(match.group("retries")),
            "attempts": int(match.group("attempts")),
            "rate_per_min": float(match.group("rate")),
        }
    return latest


def _load_status_rows(status_dir: Path, stage_order: List[str]) -> List[Dict]:
    rows: List[Dict] = []
    for stage in stage_order:
        path = status_dir / "{}.json".format(stage)
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
        else:
            row = {"stage": stage, "status": "PENDING"}
        row.setdefault("stage", stage)
        rows.append(row)
    return rows


def _parallel_batch_logs(row: Dict) -> List[Path]:
    log_path = row.get("log_path")
    if not log_path:
        return []
    path = Path(str(log_path))
    stage_dir = path.parent / str(row.get("stage"))
    if not stage_dir.exists() or not stage_dir.is_dir():
        return []
    return sorted(stage_dir.glob("batch_*.log"))


def _aggregate_parallel_progress(row: Dict) -> Optional[Dict[str, object]]:
    batch_logs = _parallel_batch_logs(row)
    if not batch_logs:
        return None
    total_current = 0
    total_total = 0
    active_workers = 0
    last_case_id = ""
    last_label = ""
    max_eta_seconds: Optional[int] = None
    max_total_estimated_seconds: Optional[int] = None
    for log_path in batch_logs:
        if not log_path.exists():
            continue
        parsed = parse_tqdm_progress(log_path.read_text(encoding="utf-8", errors="ignore"))
        current = parsed.get("current")
        total = parsed.get("total")
        if current is None or total is None:
            continue
        total_current += int(current)
        total_total += int(total)
        active_workers += 1
        if parsed.get("case_id"):
            last_case_id = str(parsed["case_id"])
        if parsed.get("label"):
            last_label = str(parsed["label"])
        eta_seconds = parsed.get("eta_seconds")
        elapsed_seconds = parsed.get("elapsed_seconds")
        if isinstance(eta_seconds, int):
            max_eta_seconds = eta_seconds if max_eta_seconds is None else max(max_eta_seconds, eta_seconds)
        if isinstance(eta_seconds, int) and isinstance(elapsed_seconds, int):
            estimate = eta_seconds + elapsed_seconds
            max_total_estimated_seconds = (
                estimate
                if max_total_estimated_seconds is None
                else max(max_total_estimated_seconds, estimate)
            )
    if total_total == 0:
        return None
    return {
        "current": total_current,
        "total": total_total,
        "active_workers": active_workers,
        "case_id": last_case_id,
        "label": last_label,
        "eta_seconds": max_eta_seconds,
        "estimated_total_seconds": max_total_estimated_seconds,
    }


def _aggregate_pool_progress(row: Dict) -> Optional[Dict[str, object]]:
    log_path = row.get("log_path")
    if not log_path:
        return None
    path = Path(str(log_path))
    if not path.exists():
        return None
    return parse_llm_pool_progress(path.read_text(encoding="utf-8", errors="ignore"))


def _parse_repeatability_meta(row: Dict) -> Optional[Tuple[int, int, Path]]:
    log_path = row.get("log_path")
    output_dir = row.get("output_dir")
    if not log_path or not output_dir:
        return None
    log_text = Path(str(log_path)).read_text(encoding="utf-8", errors="ignore") if Path(str(log_path)).exists() else ""
    repeat_match = re.findall(r"--- Repeat\s+(\d+)/(\d+)\s+---", log_text)
    if not repeat_match:
        return None
    current_repeat, total_repeats = repeat_match[-1]
    case_ids_match = re.search(r"Repeat Case IDs:\s+(?P<path>.+)", log_text)
    if not case_ids_match:
        return None
    case_ids_path = Path(case_ids_match.group("path").strip())
    if not case_ids_path.exists():
        return None
    repeat_case_count = sum(1 for line in case_ids_path.read_text(encoding="utf-8").splitlines() if line.strip())
    return int(current_repeat), repeat_case_count, Path(str(output_dir)) / "repeat_runs"


def _aggregate_repeatability_progress(row: Dict) -> Optional[Dict[str, object]]:
    if str(row.get("stage")) != "repeatability":
        return None
    meta = _parse_repeatability_meta(row)
    if meta is None:
        return None
    current_repeat, repeat_case_count, repeat_root = meta
    log_text = Path(str(row.get("log_path"))).read_text(encoding="utf-8", errors="ignore")
    total_repeat_match = re.findall(r"--- Repeat\s+\d+/(\d+)\s+---", log_text)
    if not total_repeat_match:
        return None
    total_repeats = int(total_repeat_match[-1])
    completed_repeats = 0
    for repeat_idx in range(1, current_repeat):
        merged = repeat_root / f"repeat_{repeat_idx}" / "gt_bdi.jsonl"
        if merged.exists():
            completed_repeats += 1
    current_repeat_logs = sorted((repeat_root / f"repeat_{current_repeat}" / "logs").glob("batch_*.log"))
    if not current_repeat_logs:
        return None
    current_progress = 0
    current_total = 0
    active_workers = 0
    last_case_id = ""
    max_eta_seconds: Optional[int] = None
    max_total_estimated_seconds: Optional[int] = None
    for log_path in current_repeat_logs:
        parsed = parse_tqdm_progress(log_path.read_text(encoding="utf-8", errors="ignore"))
        if parsed.get("current") is None or parsed.get("total") is None:
            continue
        current_progress += int(parsed["current"])
        current_total += int(parsed["total"])
        active_workers += 1
        if parsed.get("case_id"):
            last_case_id = str(parsed["case_id"])
        if isinstance(parsed.get("eta_seconds"), int):
            max_eta_seconds = (
                int(parsed["eta_seconds"])
                if max_eta_seconds is None
                else max(max_eta_seconds, int(parsed["eta_seconds"]))
            )
        if isinstance(parsed.get("eta_seconds"), int) and isinstance(parsed.get("elapsed_seconds"), int):
            estimate = int(parsed["eta_seconds"]) + int(parsed["elapsed_seconds"])
            max_total_estimated_seconds = (
                estimate
                if max_total_estimated_seconds is None
                else max(max_total_estimated_seconds, estimate)
            )
    if current_total == 0 or repeat_case_count == 0:
        return None
    completed_items = completed_repeats * repeat_case_count + current_progress
    total_items = total_repeats * repeat_case_count
    remaining_repeats_after_current = max(total_repeats - current_repeat, 0)
    total_eta_seconds = max_eta_seconds
    if max_total_estimated_seconds is not None:
        total_eta_seconds = (max_eta_seconds or 0) + remaining_repeats_after_current * max_total_estimated_seconds
    return {
        "current": completed_items,
        "total": total_items,
        "active_workers": active_workers,
        "case_id": last_case_id,
        "label": f"repeat {current_repeat}/{total_repeats}",
        "eta_seconds": total_eta_seconds,
    }


def _stage_progress(row: Dict) -> Optional[Dict[str, object]]:
    repeatability = _aggregate_repeatability_progress(row)
    if repeatability is not None:
        return repeatability
    pool = _aggregate_pool_progress(row)
    if pool is not None:
        return pool
    return _aggregate_parallel_progress(row)


def _render_progress_cell(row: Dict) -> str:
    stage_progress = _stage_progress(row)
    if stage_progress is not None:
        return "{}/{}".format(stage_progress["current"], stage_progress["total"])
    log_path = row.get("log_path")
    if not log_path:
        return "-"
    path = Path(str(log_path))
    if not path.exists():
        return "-"
    parsed = parse_tqdm_progress(path.read_text(encoding="utf-8", errors="ignore"))
    current = parsed.get("current")
    total = parsed.get("total")
    if current is None or total is None:
        return "-"
    return "{}/{}".format(current, total)


def _render_eta_cell(row: Dict) -> str:
    stage_progress = _stage_progress(row)
    if stage_progress is not None:
        return _format_seconds(stage_progress.get("eta_seconds"))
    log_path = row.get("log_path")
    if not log_path:
        return "-"
    path = Path(str(log_path))
    if not path.exists():
        return "-"
    parsed = parse_tqdm_progress(path.read_text(encoding="utf-8", errors="ignore"))
    return _format_seconds(parsed.get("eta_seconds"))


def _render_detail_cell(row: Dict) -> str:
    stage_progress = _stage_progress(row)
    if stage_progress is not None:
        bits: List[str] = []
        if stage_progress.get("label"):
            bits.append(str(stage_progress["label"]))
        if stage_progress.get("worker_count") is not None:
            bits.append(
                "workers={}/{}".format(
                    stage_progress["active_workers"],
                    stage_progress["worker_count"],
                )
            )
        else:
            bits.append("workers={}".format(stage_progress["active_workers"]))
        if stage_progress.get("case_id"):
            bits.append("case={}".format(stage_progress["case_id"]))
        for key in ("ready", "cooldown", "failed_skipped", "retries"):
            if stage_progress.get(key) is not None:
                bits.append("{}={}".format(key, stage_progress[key]))
        return ", ".join(bits)
    if row.get("message"):
        return str(row["message"])
    log_path = row.get("log_path")
    if not log_path:
        return "-"
    path = Path(str(log_path))
    if not path.exists():
        return "-"
    parsed = parse_tqdm_progress(path.read_text(encoding="utf-8", errors="ignore"))
    bits: List[str] = []
    if parsed.get("label"):
        bits.append(str(parsed["label"]))
    if parsed.get("case_id"):
        bits.append("case={}".format(parsed["case_id"]))
    if parsed.get("turn") is not None:
        bits.append("turn={}".format(parsed["turn"]))
    return ", ".join(bits) if bits else "-"


def _render_elapsed_and_overall_eta(run_root: str, rows: List[Dict]) -> Tuple[str, str]:
    manifest_path = Path(run_root) / "manifest" / "run_manifest.json"
    elapsed = "-"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        created_at = _parse_iso_utc(str(manifest.get("created_at_utc") or ""))
        if created_at is not None:
            elapsed_seconds = int((datetime.now(timezone.utc) - created_at).total_seconds())
            elapsed = _format_seconds(elapsed_seconds)
    total_eta_seconds = 0
    has_eta = False
    for row in rows:
        stage_progress = _stage_progress(row)
        if stage_progress is not None and isinstance(stage_progress.get("eta_seconds"), int):
            total_eta_seconds += int(stage_progress["eta_seconds"])
            has_eta = True
        elif row.get("status") == "RUNNING":
            log_path = row.get("log_path")
            if log_path and Path(str(log_path)).exists():
                parsed = parse_tqdm_progress(Path(str(log_path)).read_text(encoding="utf-8", errors="ignore"))
                if isinstance(parsed.get("eta_seconds"), int):
                    total_eta_seconds += int(parsed["eta_seconds"])
                    has_eta = True
    return elapsed, _format_seconds(total_eta_seconds) if has_eta else "-"


def render_run_progress(
    run_root: str,
    run_id: str,
    mode: str,
    split_name: str,
    stage_order: List[str],
) -> str:
    rows = _load_status_rows(Path(run_root) / "status", stage_order)
    completed = sum(1 for row in rows if row.get("status") == "SUCCESS")
    elapsed, overall_eta = _render_elapsed_and_overall_eta(run_root, rows)
    lines = [
        "==========================================",
        "BDI Run Progress",
        "==========================================",
        "Run ID: {}".format(run_id),
        "Mode: {}".format(mode),
        "Split: {}".format(split_name),
        "Completed Stages: {}/{}".format(completed, len(stage_order)),
        "Elapsed: {}".format(elapsed),
        "Est. Remaining: {}".format(overall_eta),
        "",
        "Stage | Status  | Progress | ETA      | Detail",
        "----- | ------- | -------- | -------- | ------",
    ]
    for row in rows:
        lines.append(
            "{stage} | {status:<7} | {progress:<8} | {eta:<8} | {detail}".format(
                stage=row.get("stage"),
                status=row.get("status", "PENDING"),
                progress=_render_progress_cell(row),
                eta=_render_eta_cell(row),
                detail=_render_detail_cell(row),
            )
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render benchmark run progress.")
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--split-name", required=True)
    parser.add_argument("--stage-order", nargs="+", required=True)
    args = parser.parse_args()
    print(
        render_run_progress(
            run_root=args.run_root,
            run_id=args.run_id,
            mode=args.mode,
            split_name=args.split_name,
            stage_order=args.stage_order,
        )
    )


if __name__ == "__main__":
    main()
