"""Build lightweight v2 conversation traces directly from raw *_conversation.json files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .io_utils import iter_jsonl, write_jsonl
from .text_utils import normalize_ws
from .trace_normalizer import _infer_speaker


def _infer_meta_from_input_dir(input_dir: Path) -> Dict[str, str]:
    parts = list(input_dir.resolve().parts)
    if len(parts) >= 5:
        return {
            "architecture": parts[-5],
            "stage": parts[-4],
            "model": parts[-3],
            "setting": parts[-2],
            "trial": parts[-1],
        }
    return {
        "architecture": "unknown_architecture",
        "stage": "inital",
        "model": "unknown_model",
        "setting": "unknown_setting",
        "trial": "unknown_trial",
    }


def _discover_conversations(input_dir: Path) -> List[Path]:
    return sorted(input_dir.rglob("*_conversation.json"))


def _case_id_from_path(path: Path) -> str:
    return path.name.replace("_conversation.json", "")


def _load_case_ids(case_ids_file: Optional[str]) -> Optional[set]:
    if not case_ids_file:
        return None
    path = Path(case_ids_file).expanduser().resolve()
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _normalize_turns(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    turns: List[Dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        turn_id = idx + 1
        content_raw = msg.get("content")
        if isinstance(content_raw, str):
            content = normalize_ws(content_raw)
        else:
            content = normalize_ws(json.dumps(content_raw, ensure_ascii=False))
        sender_id, sender_role, _conf = _infer_speaker(msg.get("name"), content, turn_id)
        turns.append(
            {
                "turn_id": turn_id,
                "sender_id": sender_id,
                "sender_role": sender_role,
                "content": content,
                "timestamp": msg.get("timestamp"),
            }
        )
    return turns


def _build_case_context(case_row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    case_row = case_row or {}
    evidence_bank = case_row.get("evidence_bank") or []
    return {
        "ground_truth": str(case_row.get("ground_truth") or ""),
        "gold_goals": [str(goal) for goal in (case_row.get("gold_goals") or []) if str(goal).strip()],
        "evidence_bank_ids": [
            str(item.get("evidence_id") or "")
            for item in evidence_bank
            if str(item.get("evidence_id") or "").strip()
        ],
        "achieved_goals_union": [],
    }


def build_agent_conversation_traces(
    input_dir: str,
    bdi_cases_path: str,
    output_path: str,
    case_ids_file: Optional[str] = None,
    stage_filter: str = "",
) -> Dict[str, Any]:
    input_path = Path(input_dir).expanduser().resolve()
    meta = _infer_meta_from_input_dir(input_path)
    selected_case_ids = _load_case_ids(case_ids_file)
    stage_filter = str(stage_filter or "").strip()

    case_rows_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in iter_jsonl(bdi_cases_path):
        key = (str(row.get("case_id") or ""), str(row.get("stage") or "inital"))
        case_rows_by_key[key] = row

    rows: List[Dict[str, Any]] = []
    skipped_by_case_ids = 0
    skipped_by_stage = 0
    parse_errors = 0

    for conversation_path in _discover_conversations(input_path):
        case_id = _case_id_from_path(conversation_path)
        if selected_case_ids is not None and case_id not in selected_case_ids:
            skipped_by_case_ids += 1
            continue

        try:
            messages = json.loads(conversation_path.read_text(encoding="utf-8"))
        except Exception:
            parse_errors += 1
            continue
        if not isinstance(messages, list):
            parse_errors += 1
            continue

        stage = meta["stage"]
        if stage_filter and stage != stage_filter:
            skipped_by_stage += 1
            continue

        case_row = case_rows_by_key.get((case_id, stage))
        turns = _normalize_turns(messages)
        trace_id = "{}:{}:{}:{}:{}:{}".format(
            meta["architecture"],
            stage,
            meta["model"],
            meta["setting"],
            meta["trial"],
            case_id,
        )
        rows.append(
            {
                "trace_id": trace_id,
                "run_id": trace_id,
                "case_id": case_id,
                "stage": stage,
                "model": meta["model"],
                "architecture": meta["architecture"],
                "turns": turns,
                "case_context": _build_case_context(case_row),
            }
        )

    write_jsonl(output_path, rows)
    return {
        "input_dir": str(input_path),
        "bdi_cases_path": bdi_cases_path,
        "output_path": output_path,
        "trace_count": len(rows),
        "stage_filter": stage_filter,
        "case_ids_file": case_ids_file,
        "skipped_by_case_ids": skipped_by_case_ids,
        "skipped_by_stage": skipped_by_stage,
        "parse_errors": parse_errors,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build lightweight v2 conversation traces.")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--bdi_cases_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--case_ids_file", default=None)
    parser.add_argument("--stage_filter", default="")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    summary = build_agent_conversation_traces(
        input_dir=args.input_dir,
        bdi_cases_path=args.bdi_cases_path,
        output_path=args.output_path,
        case_ids_file=args.case_ids_file,
        stage_filter=args.stage_filter,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
