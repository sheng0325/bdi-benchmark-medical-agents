#!/usr/bin/env python3
"""Build agent-trace extraction artifacts from an output trial directory.

Input expectation:
- A directory containing one or more `*_conversation.json` files.
- Optional: a sibling `<case_id>.json` for richer case metadata.

This script prepares a temporary single-batch dataset from those pairs and runs:
1) bdi_convert_cases.py
2) bdi_normalize_trace.py
3) bdi_extract.py
4) bdi_ground_verify.py
5) agent_trace/bdi_build_agent_trace.py

No metric scoring is computed here.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bdi_bench.text_utils import parse_embedded_json_object
from tqdm import tqdm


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


def _discover_pairs(input_dir: Path) -> Tuple[List[Tuple[Path, Optional[Path]]], List[str]]:
    pairs: List[Tuple[Path, Optional[Path]]] = []
    missing_case: List[str] = []
    for conv in sorted(input_dir.rglob("*_conversation.json")):
        case_json = conv.with_name(conv.name.replace("_conversation.json", ".json"))
        if case_json.exists():
            pairs.append((conv, case_json))
        else:
            missing_case.append(str(conv))
            pairs.append((conv, None))
    return pairs, missing_case


def _extract_presentation_from_conversation(conv_json_path: Path) -> str:
    try:
        conv = json.load(open(conv_json_path, "r", encoding="utf-8"))
    except Exception:
        return ""
    if not isinstance(conv, list) or not conv:
        return ""

    first = conv[0]
    raw_content = first.get("content") if isinstance(first, dict) else first
    if not isinstance(raw_content, str):
        raw_content = json.dumps(raw_content, ensure_ascii=False)

    obj, _ = parse_embedded_json_object(raw_content)
    if isinstance(obj, dict) and obj:
        return json.dumps(obj, ensure_ascii=False, indent=2)

    # Fallback 1: common pattern in this repo:
    #   ... recommended tests. "{\n \"Basic Information\": ... }"
    start = raw_content.find('"{')
    end = raw_content.rfind('}"')
    if start != -1 and end != -1 and end > start:
        quoted_block = raw_content[start : end + 2]
        try:
            decoded = json.loads(quoted_block)  # decode escaped JSON string
            obj2, _ = parse_embedded_json_object(decoded if isinstance(decoded, str) else str(decoded))
            if isinstance(obj2, dict) and obj2:
                return json.dumps(obj2, ensure_ascii=False, indent=2)
        except Exception:
            pass

    # Fallback 2: coarse brace window
    l = raw_content.find("{")
    r = raw_content.rfind("}")
    if l != -1 and r != -1 and r > l:
        candidate = raw_content[l : r + 1]
        obj3, _ = parse_embedded_json_object(candidate)
        if isinstance(obj3, dict) and obj3:
            return json.dumps(obj3, ensure_ascii=False, indent=2)

    return raw_content


def _load_case_record(conv_json_path: Path, case_json_path: Optional[Path]) -> Dict:
    if case_json_path and case_json_path.exists():
        data = json.load(open(case_json_path, "r", encoding="utf-8"))
        case_url = str(data.get("Crl", case_json_path.stem))
        presentation = data.get("Presentation", "")
        final_name = data.get("Name")
        case_type = data.get("Type")
    else:
        case_url = conv_json_path.stem.replace("_conversation", "")
        presentation = _extract_presentation_from_conversation(conv_json_path)
        final_name = None
        case_type = None

    return {
        "Case URL": case_url,
        "Final Name": final_name,
        "Type": case_type,
        "Initial Presentation": presentation,
        "Follow-up Presentation": presentation,
    }


def _run_cmd(cmd: List[str]) -> None:
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))


def _resolve_llm_model_config(
    work_dir: Path,
    model_config_path: str,
    config_list_path: Optional[str],
    model_tag: Optional[str],
    inferred_tag: Optional[str],
) -> Tuple[str, Dict]:
    """Return model config path for bdi_extract/bdi_ground_verify in llm mode.

    Priority:
    1) If model_tag/config_list is provided, resolve from config_list by tag.
    2) Else if inferred_tag is available, try config_list by inferred tag.
    3) Fallback to model_config_path as-is.
    """
    chosen_tag = model_tag or inferred_tag
    if not config_list_path or not chosen_tag:
        return model_config_path, {
            "source": "model_config_direct",
            "model_tag": model_tag,
            "resolved_tag": None,
        }

    cfg_list = json.load(open(config_list_path, "r", encoding="utf-8"))
    if not isinstance(cfg_list, list):
        raise ValueError("config_list must be a JSON array: {}".format(config_list_path))

    selected = None
    for item in cfg_list:
        tags = item.get("tags") or []
        if isinstance(tags, list) and chosen_tag in tags:
            selected = item
            break
    if not selected:
        raise ValueError("No model entry with tag '{}' found in {}".format(chosen_tag, config_list_path))

    model = str(selected.get("model") or "").strip()
    base_url = str(selected.get("base_url") or "").strip()
    api_key = str(selected.get("api_key") or "").strip()
    if not model or not base_url:
        raise ValueError(
            "Selected config_list entry missing model/base_url for tag '{}': {}".format(chosen_tag, selected)
        )

    out_cfg = {
        "provider": "compatible",
        "model": model,
        "base_url": base_url,
        "api_key": api_key,
        "timeout": 120,
        "temperature": 0,
        "max_retries": 3,
        "max_output_tokens": 1800,
        "request_interval_sec": 0.0,
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = work_dir / "model_config_from_tag.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_cfg, f, ensure_ascii=False, indent=2)
    return str(out_path), {
        "source": "config_list_tag",
        "model_tag": model_tag,
        "resolved_tag": chosen_tag,
        "resolved_model": model,
        "resolved_base_url": base_url,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run agent-trace extraction from an output trial directory.")
    parser.add_argument("--input_dir", required=True, help="Directory containing conversation/case json files.")
    parser.add_argument("--output_dir", required=True, help="Directory to write all extraction artifacts.")
    parser.add_argument("--extract_mode", choices=["rule", "llm"], default="rule")
    parser.add_argument("--verify_mode", choices=["lexical", "llm"], default="lexical")
    parser.add_argument("--model_config", default="configs/bdi/model_provider.yaml")
    parser.add_argument("--config_list", default=None, help="Optional config_list.json path for tag-based LLM config.")
    parser.add_argument("--model_tag", default=None, help="Optional model tag in config_list (e.g., deepseek-chat).")
    parser.add_argument("--support_labels", default="supported")
    parser.add_argument("--max_cases", type=int, default=0, help="Process only first N cases (0 means all).")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if args.config_list:
        args.config_list = str(Path(args.config_list).expanduser().resolve())
    maybe_model_cfg = Path(args.model_config).expanduser()
    if maybe_model_cfg.exists():
        args.model_config = str(maybe_model_cfg.resolve())

    if not input_dir.exists():
        raise FileNotFoundError(f"input_dir not found: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    meta = _infer_meta_from_input_dir(input_dir)
    inferred_tag = meta.get("model")
    pairs, missing_case = _discover_pairs(input_dir)
    if args.max_cases > 0:
        pairs = pairs[: args.max_cases]
    if not pairs:
        raise RuntimeError("No valid conversation/case pairs found.")

    staged_root = work_dir / "staged_output"
    staged_trial_dir = staged_root / meta["architecture"] / meta["stage"] / meta["model"] / meta["setting"] / meta["trial"]
    staged_trial_dir.mkdir(parents=True, exist_ok=True)

    dataset_json = work_dir / "dataset_from_output.json"
    case_records: List[Dict] = []
    for conv_path, case_path in tqdm(pairs, desc="Prepare pairs", unit="case"):
        case_records.append(_load_case_record(conv_path, case_path))
        shutil.copy2(conv_path, staged_trial_dir / conv_path.name)

    with open(dataset_json, "w", encoding="utf-8") as f:
        json.dump({"Cases": case_records}, f, ensure_ascii=False, indent=2)

    cases_jsonl = output_dir / "bdi_cases_from_output.jsonl"
    raw_jsonl = output_dir / "bdi_raw_traces_from_output.jsonl"
    extracted_jsonl = output_dir / "bdi_extracted_from_output.jsonl"
    verified_jsonl = output_dir / "bdi_verified_from_output.jsonl"
    agent_trace_jsonl = output_dir / "bdi_agent_traces_from_output.jsonl"
    date_tag = datetime.now().strftime("%Y%m%d")
    agent_trace_summary = output_dir / f"bdi_agent_trace_summary_from_output_{date_tag}.json"

    resolved_model_config = args.model_config
    llm_resolve_meta = {}
    if args.extract_mode == "llm" or args.verify_mode == "llm":
        resolved_model_config, llm_resolve_meta = _resolve_llm_model_config(
            work_dir=work_dir,
            model_config_path=args.model_config,
            config_list_path=args.config_list,
            model_tag=args.model_tag,
            inferred_tag=inferred_tag,
        )

    step_bar = tqdm(total=5, desc="Pipeline", unit="step")

    _run_cmd(
        [
            sys.executable,
            str(REPO_ROOT / "bdi_convert_cases.py"),
            "--input",
            str(dataset_json),
            "--output",
            str(cases_jsonl),
            "--overwrite",
        ]
    )
    step_bar.update(1)

    _run_cmd(
        [
            sys.executable,
            str(REPO_ROOT / "bdi_normalize_trace.py"),
            "--input_dir",
            str(staged_root),
            "--output",
            str(raw_jsonl),
            "--overwrite",
        ]
    )
    step_bar.update(1)

    extract_cmd = [
        sys.executable,
        str(REPO_ROOT / "bdi_extract.py"),
        "--mode",
        args.extract_mode,
        "--raw_traces",
        str(raw_jsonl),
        "--cases",
        str(cases_jsonl),
        "--output",
        str(extracted_jsonl),
        "--overwrite",
    ]
    if args.extract_mode == "llm":
        extract_cmd.extend(["--model_config", resolved_model_config])
    _run_cmd(extract_cmd)
    step_bar.update(1)

    verify_cmd = [
        sys.executable,
        str(REPO_ROOT / "bdi_ground_verify.py"),
        "--mode",
        args.verify_mode,
        "--extracted",
        str(extracted_jsonl),
        "--cases",
        str(cases_jsonl),
        "--output",
        str(verified_jsonl),
        "--overwrite",
    ]
    if args.verify_mode == "llm":
        verify_cmd.extend(["--model_config", resolved_model_config])
    _run_cmd(verify_cmd)
    step_bar.update(1)

    _run_cmd(
        [
            sys.executable,
            str(REPO_ROOT / "agent_trace" / "bdi_build_agent_trace.py"),
            "--verified",
            str(verified_jsonl),
            "--cases",
            str(cases_jsonl),
            "--output",
            str(agent_trace_jsonl),
            "--summary",
            str(agent_trace_summary),
            "--support_labels",
            args.support_labels,
            "--overwrite",
        ]
    )
    step_bar.update(1)
    step_bar.close()

    prep_summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "meta": meta,
        "pairs_total": len(pairs),
        "conversations_without_case_json": missing_case,
        "artifacts": {
            "cases_jsonl": str(cases_jsonl),
            "raw_jsonl": str(raw_jsonl),
            "extracted_jsonl": str(extracted_jsonl),
            "verified_jsonl": str(verified_jsonl),
            "agent_trace_jsonl": str(agent_trace_jsonl),
            "agent_trace_summary": str(agent_trace_summary),
        },
        "modes": {
            "extract_mode": args.extract_mode,
            "verify_mode": args.verify_mode,
        },
        "llm_config_resolution": llm_resolve_meta,
    }
    prep_summary_path = output_dir / f"run_prep_summary_{date_tag}.json"
    with open(prep_summary_path, "w", encoding="utf-8") as f:
        json.dump(prep_summary, f, ensure_ascii=False, indent=2)

    print(json.dumps({"status": "ok", "prep_summary": str(prep_summary_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
