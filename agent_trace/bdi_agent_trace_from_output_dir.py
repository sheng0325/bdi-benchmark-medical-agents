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


def _discover_pairs(
    input_dir: Path,
) -> Tuple[List[Tuple[Path, Optional[Path]]], List[str]]:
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


def _case_id_from_conversation_path(conv_path: Path) -> str:
    return conv_path.name.replace("_conversation.json", "")


def _load_case_ids_file(case_ids_file: Optional[str]) -> Optional[set]:
    if not case_ids_file:
        return None
    path = Path(case_ids_file).expanduser().resolve()
    with open(path, "r", encoding="utf-8") as f:
        case_ids = {line.strip() for line in f if line.strip()}
    return case_ids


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
            obj2, _ = parse_embedded_json_object(
                decoded if isinstance(decoded, str) else str(decoded)
            )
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


def _annotate_original_index(jsonl_path: Path, start_index: int) -> None:
    rows: List[str] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            row["_original_index"] = start_index + idx
            rows.append(json.dumps(row, ensure_ascii=False))

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(row + "\n")


def _extend_optional_arg(cmd: List[str], flag: str, value) -> None:
    if value is not None:
        cmd.extend([flag, str(value)])


def _build_extract_cmd(
    repo_root: Path,
    raw_jsonl: Path,
    cases_jsonl: Path,
    extracted_jsonl: Path,
    args: argparse.Namespace,
    resolved_model_config: str,
) -> List[str]:
    cmd = [
        sys.executable,
        str(repo_root / "bdi_extract.py"),
        "--mode",
        args.extract_mode,
        "--raw_traces",
        str(raw_jsonl),
        "--cases",
        str(cases_jsonl),
        "--output",
        str(extracted_jsonl),
        "--quality_profile",
        args.quality_profile,
        "--chunk_chars",
        str(args.chunk_chars),
        "--max_retries",
        str(args.max_retries),
        "--overwrite",
    ]
    if args.extract_mode == "llm":
        cmd.extend(["--model_config", resolved_model_config])
    if getattr(args, "llm_pool_mode", False):
        cmd.extend(
            [
                "--llm_pool_mode",
                "--config_list",
                getattr(args, "config_list", ""),
                "--pool_checkpoint",
                str(extracted_jsonl.with_name("bdi_extract_pool_tasks.jsonl")),
                "--pool_task_max_attempts",
                str(getattr(args, "pool_task_max_attempts", 5)),
                "--pool_retry_cooldown_initial",
                str(getattr(args, "pool_retry_cooldown_initial", 10.0)),
                "--pool_retry_cooldown_max",
                str(getattr(args, "pool_retry_cooldown_max", 60.0)),
                "--pool_request_interval",
                str(getattr(args, "pool_request_interval", 0.5)),
                "--pool_progress_interval",
                str(getattr(args, "pool_progress_interval", 10.0)),
                "--pool_log_path",
                str(extracted_jsonl.with_name("bdi_extract_pool_progress.jsonl")),
            ]
        )
        key_file_path = getattr(args, "key_file_path", None)
        key_tags = getattr(args, "key_tags", []) or []
        if key_file_path:
            cmd.extend(["--key_file_path", key_file_path])
        else:
            for tag in key_tags:
                cmd.extend(["--key_tag", tag])

    _extend_optional_arg(cmd, "--belief_min_overlap", args.belief_min_overlap)
    _extend_optional_arg(cmd, "--max_beliefs_per_turn", args.max_beliefs_per_turn)
    _extend_optional_arg(cmd, "--evidence_context_top_k", args.evidence_context_top_k)

    if args.filter_meta_beliefs is True:
        cmd.append("--filter_meta_beliefs")
    elif args.filter_meta_beliefs is False:
        cmd.append("--no_filter_meta_beliefs")

    return cmd


def _build_verify_cmd(
    repo_root: Path,
    extracted_jsonl: Path,
    cases_jsonl: Path,
    verified_jsonl: Path,
    args: argparse.Namespace,
    resolved_model_config: str,
) -> List[str]:
    cmd = [
        sys.executable,
        str(repo_root / "bdi_ground_verify.py"),
        "--mode",
        args.verify_mode,
        "--extracted",
        str(extracted_jsonl),
        "--cases",
        str(cases_jsonl),
        "--output",
        str(verified_jsonl),
        "--quality_profile",
        args.verify_quality_profile,
        "--support_tau",
        str(args.support_tau),
        "--partial_tau",
        str(args.partial_tau),
        "--max_retries",
        str(args.verify_max_retries),
        "--link_policy",
        args.link_policy,
        "--overwrite",
    ]
    if args.verify_mode == "llm":
        cmd.extend(["--model_config", resolved_model_config])

    _extend_optional_arg(cmd, "--candidate_top_k", args.candidate_top_k)
    return cmd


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
        raise ValueError(
            "config_list must be a JSON array: {}".format(config_list_path)
        )

    selected = None
    for item in cfg_list:
        tags = item.get("tags") or []
        if isinstance(tags, list) and chosen_tag in tags:
            selected = item
            break
    if not selected:
        raise ValueError(
            "No model entry with tag '{}' found in {}".format(
                chosen_tag, config_list_path
            )
        )

    model = str(selected.get("model") or "").strip()
    base_url = str(selected.get("base_url") or "").strip()
    api_key = str(selected.get("api_key") or "").strip()
    if not model or not base_url:
        raise ValueError(
            "Selected config_list entry missing model/base_url for tag '{}': {}".format(
                chosen_tag, selected
            )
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
    parser = argparse.ArgumentParser(
        description="Run agent-trace extraction from an output trial directory."
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Directory containing conversation/case json files.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to write all extraction artifacts.",
    )
    parser.add_argument("--extract_mode", choices=["rule", "llm"], default="rule")
    parser.add_argument("--verify_mode", choices=["lexical", "llm"], default="lexical")
    parser.add_argument("--model_config", default="configs/bdi/model_provider.yaml")
    parser.add_argument(
        "--config_list",
        default=None,
        help="Optional config_list.json path for tag-based LLM config.",
    )
    parser.add_argument(
        "--model_tag",
        default=None,
        help="Optional model tag in config_list (e.g., deepseek-chat).",
    )
    parser.add_argument(
        "--llm_pool_mode",
        action="store_true",
        help="Use request-level API key pool for bdi_extract.py LLM extraction.",
    )
    parser.add_argument("--key_tag", dest="key_tags", action="append", default=[])
    parser.add_argument("--key_file_path", default=None)
    parser.add_argument("--pool_task_max_attempts", type=int, default=5)
    parser.add_argument("--pool_retry_cooldown_initial", type=float, default=10.0)
    parser.add_argument("--pool_retry_cooldown_max", type=float, default=60.0)
    parser.add_argument("--pool_request_interval", type=float, default=0.5)
    parser.add_argument("--pool_progress_interval", type=float, default=10.0)
    parser.add_argument("--support_labels", default="supported")
    parser.add_argument(
        "--quality_profile",
        choices=["balanced", "high_precision", "high_linkage", "eval_balanced"],
        default="high_linkage",
        help="Extraction quality profile passed to bdi_extract.py.",
    )
    parser.add_argument(
        "--verify_quality_profile",
        choices=["balanced", "high_precision", "high_linkage", "eval_balanced"],
        default="high_linkage",
        help="Verification quality profile passed to bdi_ground_verify.py.",
    )
    parser.add_argument("--chunk_chars", type=int, default=3500)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--verify_max_retries", type=int, default=3)
    parser.add_argument("--belief_min_overlap", type=float, default=None)
    parser.add_argument("--max_beliefs_per_turn", type=int, default=None)
    parser.add_argument("--evidence_context_top_k", type=int, default=None)
    parser.add_argument("--support_tau", type=float, default=0.70)
    parser.add_argument("--partial_tau", type=float, default=0.40)
    parser.add_argument("--candidate_top_k", type=int, default=None)
    parser.add_argument(
        "--link_policy",
        choices=["strict", "trace"],
        default="trace",
        help="Evidence linking policy passed to bdi_ground_verify.py.",
    )
    parser.add_argument(
        "--filter_meta_beliefs",
        dest="filter_meta_beliefs",
        action="store_true",
        help="Filter meta/process beliefs during LLM extraction.",
    )
    parser.add_argument(
        "--no_filter_meta_beliefs",
        dest="filter_meta_beliefs",
        action="store_false",
        help="Disable meta/process belief filtering during LLM extraction.",
    )
    parser.set_defaults(filter_meta_beliefs=None)
    parser.add_argument(
        "--max_cases",
        type=int,
        default=0,
        help="Process only first N cases (0 means all).",
    )
    parser.add_argument(
        "--batch_start",
        type=int,
        default=0,
        help="Start from this case index (0-based, after max_cases).",
    )
    parser.add_argument(
        "--case_ids_file",
        default=None,
        help="Optional newline-delimited case_id file; when set, only those cases are processed.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if args.config_list:
        args.config_list = str(Path(args.config_list).expanduser().resolve())
    else:
        args.config_list = str((REPO_ROOT / "configs" / "config_list.json").resolve())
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
    selected_case_ids = _load_case_ids_file(args.case_ids_file)
    if selected_case_ids is not None:
        pairs = [
            pair
            for pair in pairs
            if _case_id_from_conversation_path(pair[0]) in selected_case_ids
        ]
    if args.batch_start > 0:
        pairs = pairs[args.batch_start :]
    if args.max_cases > 0:
        pairs = pairs[: args.max_cases]
    if not pairs:
        raise RuntimeError("No valid conversation/case pairs found.")

    staged_root = work_dir / "staged_output"
    staged_trial_dir = (
        staged_root
        / meta["architecture"]
        / meta["stage"]
        / meta["model"]
        / meta["setting"]
        / meta["trial"]
    )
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
    agent_trace_summary = (
        output_dir / f"bdi_agent_trace_summary_from_output_{date_tag}.json"
    )

    resolved_model_config = args.model_config
    llm_resolve_meta = {}
    if (args.extract_mode == "llm" and not args.llm_pool_mode) or args.verify_mode == "llm":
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

    extract_cmd = _build_extract_cmd(
        repo_root=REPO_ROOT,
        raw_jsonl=raw_jsonl,
        cases_jsonl=cases_jsonl,
        extracted_jsonl=extracted_jsonl,
        args=args,
        resolved_model_config=resolved_model_config,
    )
    _run_cmd(extract_cmd)
    step_bar.update(1)

    verify_cmd = _build_verify_cmd(
        repo_root=REPO_ROOT,
        extracted_jsonl=extracted_jsonl,
        cases_jsonl=cases_jsonl,
        verified_jsonl=verified_jsonl,
        args=args,
        resolved_model_config=resolved_model_config,
    )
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

    _annotate_original_index(agent_trace_jsonl, args.batch_start)

    prep_summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "meta": meta,
        "pairs_total": len(pairs),
        "case_ids_file": args.case_ids_file,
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
        "params": {
            "quality_profile": args.quality_profile,
            "verify_quality_profile": args.verify_quality_profile,
            "chunk_chars": args.chunk_chars,
            "max_retries": args.max_retries,
            "verify_max_retries": args.verify_max_retries,
            "belief_min_overlap": args.belief_min_overlap,
            "max_beliefs_per_turn": args.max_beliefs_per_turn,
            "evidence_context_top_k": args.evidence_context_top_k,
            "support_tau": args.support_tau,
            "partial_tau": args.partial_tau,
            "candidate_top_k": args.candidate_top_k,
            "link_policy": args.link_policy,
            "support_labels": args.support_labels,
            "llm_pool_mode": args.llm_pool_mode,
            "pool_task_max_attempts": args.pool_task_max_attempts,
            "pool_request_interval": args.pool_request_interval,
        },
        "llm_config_resolution": llm_resolve_meta,
    }
    prep_summary_path = output_dir / f"run_prep_summary_{date_tag}.json"
    with open(prep_summary_path, "w", encoding="utf-8") as f:
        json.dump(prep_summary, f, ensure_ascii=False, indent=2)

    print(
        json.dumps(
            {"status": "ok", "prep_summary": str(prep_summary_path)}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
