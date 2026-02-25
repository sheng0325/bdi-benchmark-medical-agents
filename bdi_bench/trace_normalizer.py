"""Normalize raw conversation logs into turn-level records."""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .io_utils import write_jsonl
from .text_utils import normalize_ws


def _infer_path_meta(root_dir: str, path: str) -> Dict[str, str]:
    p = Path(path)
    rel = p.relative_to(Path(root_dir))
    parts = list(rel.parts)
    # Expected: <arch>/<stage>/<model>/<setting>/<trial>/<file>
    architecture = parts[-6] if len(parts) >= 6 else "unknown_architecture"
    stage = parts[-5] if len(parts) >= 5 else "unknown_stage"
    model = parts[-4] if len(parts) >= 4 else "unknown_model"
    setting = parts[-3] if len(parts) >= 3 else "unknown_setting"
    trial = parts[-2] if len(parts) >= 2 else "unknown_trial"
    filename = parts[-1]
    case_id = filename.replace("_conversation.json", "")
    run_id = "{}:{}:{}:{}:{}:{}".format(architecture, stage, model, setting, trial, case_id)
    return {
        "architecture": architecture,
        "stage": stage,
        "model": model,
        "setting": setting,
        "trial": trial,
        "case_id": case_id,
        "run_id": run_id,
    }


def _infer_speaker(name: Optional[str], content: str, turn_id: int) -> Tuple[str, str, float]:
    if isinstance(name, str) and name.strip():
        lowered = name.strip().lower()
        if "supervisor" in lowered or "critic" in lowered:
            return name.strip(), "supervisor", 1.0
        if "doctor" in lowered or "specialist" in lowered:
            return name.strip(), "doctor", 1.0
        if "admin" in lowered or "user" in lowered:
            return name.strip(), "admin", 1.0
        return name.strip(), "unknown", 0.9

    text = (content or "").lower()
    if turn_id == 1 and "here is a patient case for analysis" in text:
        return "Admin", "admin", 0.80
    if "medical supervisor" in text or "supervisor" in text:
        return "Supervisor", "supervisor", 0.70
    if "doctor" in text or "specialist" in text:
        return "DoctorPanel", "doctor", 0.50
    return "Unknown", "unknown", 0.20


def normalize_traces(input_dir: str, output_path: str) -> Dict:
    root = Path(input_dir)
    conversation_files = sorted(str(p) for p in root.rglob("*_conversation.json"))

    rows: List[Dict] = []
    parse_errors = 0
    unknown_speaker_turns = 0

    for path in conversation_files:
        meta = _infer_path_meta(input_dir, path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                messages = json.load(f)
            if not isinstance(messages, list):
                parse_errors += 1
                continue
        except Exception:
            parse_errors += 1
            continue

        for i, msg in enumerate(messages):
            turn_id = i + 1
            content_raw = msg.get("content")
            if isinstance(content_raw, str):
                content = normalize_ws(content_raw)
            else:
                content = normalize_ws(json.dumps(content_raw, ensure_ascii=False))

            speaker_id, speaker_role, conf = _infer_speaker(msg.get("name"), content, turn_id)
            if speaker_id == "Unknown":
                unknown_speaker_turns += 1

            rows.append(
                {
                    "run_id": meta["run_id"],
                    "case_id": meta["case_id"],
                    "stage": meta["stage"],
                    "turn_id": turn_id,
                    "speaker_id": speaker_id,
                    "speaker_role": speaker_role,
                    "content": content,
                    "timestamp": msg.get("timestamp"),
                    "model": meta["model"],
                    "architecture": meta["architecture"],
                    "source_path": path,
                    "speaker_recovery_confidence": conf,
                }
            )

    write_jsonl(output_path, rows)
    summary = {
        "input_dir": input_dir,
        "output_path": output_path,
        "conversation_files": len(conversation_files),
        "turn_records": len(rows),
        "parse_error_files": parse_errors,
        "unknown_speaker_turns": unknown_speaker_turns,
        "speaker_recovery_rate": (1 - unknown_speaker_turns / len(rows)) if rows else 0.0,
    }
    return summary

