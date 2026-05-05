"""Agent belief parameter search and audit utilities."""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from .bdi_comparator import run_bdi_comparison
from .gt_metrics import evaluate_gt_metrics
from .io_utils import iter_jsonl, write_json, write_jsonl
from .llm_client import generate_json, load_llm_config_by_tag
from .prompt_templates import LLM_JUDGE_SYSTEM_PROMPT, build_llm_belief_judge_prompt


DEFAULT_PARAM_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "baseline",
        "quality_profile": "high_linkage",
        "verify_quality_profile": "high_linkage",
        "max_beliefs_per_turn": 5,
        "belief_min_overlap": 0.45,
        "evidence_context_top_k": 12,
        "candidate_top_k": 10,
        "support_labels": "supported",
        "link_policy": "trace",
    },
    {
        "name": "a_track",
        "quality_profile": "eval_balanced",
        "verify_quality_profile": "eval_balanced",
        "max_beliefs_per_turn": 7,
        "belief_min_overlap": 0.38,
        "evidence_context_top_k": 12,
        "candidate_top_k": 10,
        "support_labels": "supported",
        "link_policy": "strict",
    },
    {
        "name": "coverage_balanced",
        "quality_profile": "balanced",
        "verify_quality_profile": "eval_balanced",
        "max_beliefs_per_turn": 10,
        "belief_min_overlap": 0.30,
        "evidence_context_top_k": 15,
        "candidate_top_k": 10,
        "support_labels": "supported",
        "link_policy": "strict",
    },
    {
        "name": "high_recall_audit",
        "quality_profile": "balanced",
        "verify_quality_profile": "eval_balanced",
        "max_beliefs_per_turn": 12,
        "belief_min_overlap": 0.25,
        "evidence_context_top_k": 15,
        "candidate_top_k": 12,
        "support_labels": "supported,partial",
        "link_policy": "trace",
    },
]


def _avg(values: Sequence[float]) -> float:
    return mean(values) if values else 0.0


def _med(values: Sequence[float]) -> float:
    return median(values) if values else 0.0


def _round(value: float) -> float:
    return round(float(value), 6)


def select_pilot_case_ids(case_metric_rows: Sequence[Dict], per_bucket: int = 10) -> List[str]:
    """Select low/mid/high BC cases deterministically."""
    rows = sorted(
        case_metric_rows,
        key=lambda row: (
            float((row.get("metrics") or {}).get("BC", 0.0)),
            str(row.get("case_id") or ""),
        ),
    )
    if not rows or per_bucket <= 0:
        return []

    n = len(rows)
    low = rows[:per_bucket]
    mid_start = max(0, (n - per_bucket) // 2)
    mid = rows[mid_start : mid_start + per_bucket]
    high = rows[max(0, n - per_bucket) :]

    selected: List[str] = []
    seen: Set[str] = set()
    for row in low + mid + high:
        case_id = str(row.get("case_id") or "").strip()
        if case_id and case_id not in seen:
            seen.add(case_id)
            selected.append(case_id)
    return selected


def summarize_audit_rows(audit_rows: Sequence[Dict]) -> Dict[str, float]:
    counter = Counter(str(row.get("judge_verdict") or "") for row in audit_rows)
    total = len(audit_rows)
    return {
        "audited_matches": total,
        "judge_correct_rate": _round(counter.get("correct_match", 0) / total) if total else 0.0,
        "judge_partial_rate": _round(counter.get("partial_match", 0) / total) if total else 0.0,
        "judge_noise_rate": _round(counter.get("wrong_match", 0) / total) if total else 0.0,
    }


def _drop_counter(extraction_rows: Sequence[Dict]) -> Counter:
    out: Counter = Counter()
    for row in extraction_rows:
        out.update(row.get("belief_drop_reason_counts") or {})
    return out


def summarize_search_result(
    config_name: str,
    case_metric_rows: Sequence[Dict],
    extraction_rows: Sequence[Dict],
    audit_rows: Sequence[Dict],
) -> Dict[str, Any]:
    metrics = [row.get("metrics") or {} for row in case_metric_rows]
    gt_comp = [row.get("gt_comparison") or {} for row in case_metric_rows]
    gt_beliefs = [float(row.get("gt_belief_count") or 0.0) for row in gt_comp]
    agent_beliefs = [float(row.get("agent_belief_count") or 0.0) for row in gt_comp]
    ratios = [
        agent / gt
        for agent, gt in zip(agent_beliefs, gt_beliefs)
        if gt > 0
    ]

    raw_counts = [float(row.get("belief_count_raw") or 0.0) for row in extraction_rows]
    kept_counts = [float(row.get("belief_count_kept") or 0.0) for row in extraction_rows]
    raw_total = sum(raw_counts)
    kept_total = sum(kept_counts)
    drops = _drop_counter(extraction_rows)

    result = {
        "config_name": config_name,
        "cases": len(case_metric_rows),
        "BC": _round(_avg([float(m.get("BC", 0.0)) for m in metrics])),
        "BD": _round(_avg([float(m.get("BD", 0.0)) for m in metrics])),
        "BF": _round(_avg([float(m.get("BF", 0.0)) for m in metrics])),
        "DC_acc": _round(_avg([float(m.get("DC_acc", 0.0)) for m in metrics])),
        "gt_belief_mean": _round(_avg(gt_beliefs)),
        "agent_belief_mean": _round(_avg(agent_beliefs)),
        "agent_belief_median": _round(_med(agent_beliefs)),
        "agent_gt_belief_ratio_mean": _round(_avg(ratios)),
        "raw_belief_mean": _round(_avg(raw_counts)),
        "kept_belief_mean": _round(_avg(kept_counts)),
        "belief_drop_rate": _round((raw_total - kept_total) / raw_total) if raw_total else 0.0,
        "low_overlap_drops": int(drops.get("low_overlap", 0)),
        "meta_belief_drops": int(drops.get("meta_belief", 0)),
        "no_evidence_id_drops": int(drops.get("no_evidence_id", 0)),
    }
    result.update(summarize_audit_rows(audit_rows))
    return result


def _read_jsonl(path: Path) -> List[Dict]:
    return list(iter_jsonl(str(path))) if path.exists() else []


def _write_case_ids(path: Path, case_ids: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for case_id in case_ids:
            f.write(str(case_id) + "\n")


def _matched_key(comparison: Dict) -> str:
    return "{}|{}".format(comparison.get("case_id", ""), comparison.get("gt_belief", ""))


def _baseline_matched_keys(baseline_rows: Sequence[Dict]) -> Set[str]:
    keys: Set[str] = set()
    for row in baseline_rows:
        case_id = str(row.get("case_id") or "")
        for comp in row.get("belief_comparisons") or []:
            if comp.get("matched"):
                keys.add("{}|{}".format(case_id, comp.get("gt_belief", "")))
    return keys


def _audit_candidates(
    comparison_rows: Sequence[Dict],
    baseline_rows: Sequence[Dict],
    sample_size: int,
    seed: int,
) -> List[Dict]:
    baseline_keys = _baseline_matched_keys(baseline_rows)
    candidates: List[Dict] = []
    for row in comparison_rows:
        case_id = str(row.get("case_id") or "")
        ground_truth = str(row.get("ground_truth") or "")
        for comp in row.get("belief_comparisons") or []:
            if not comp.get("matched") or not comp.get("matched_agent_belief"):
                continue
            key = "{}|{}".format(case_id, comp.get("gt_belief", ""))
            if baseline_keys and key in baseline_keys:
                continue
            candidates.append(
                {
                    "case_id": case_id,
                    "ground_truth": ground_truth,
                    "gt_belief": comp.get("gt_belief", ""),
                    "matched_agent_belief": comp.get("matched_agent_belief", ""),
                    "gt_evidence_ids": comp.get("gt_evidence_ids", []),
                    "agent_evidence_ids": comp.get("agent_evidence_ids", []),
                    "match_layer": comp.get("match_layer"),
                    "match_score": comp.get("match_score"),
                }
            )
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:sample_size]


def audit_comparisons_with_llm(
    comparison_rows: Sequence[Dict],
    baseline_rows: Sequence[Dict],
    config_list_path: str,
    model_tag: str,
    sample_size: int,
    seed: int,
    request_interval_sec: float,
) -> List[Dict]:
    model_cfg = load_llm_config_by_tag(
        tag=model_tag,
        config_list_path=config_list_path,
        temperature=0.0,
        request_interval_sec=request_interval_sec,
    )
    audit_rows: List[Dict] = []
    for item in _audit_candidates(
        comparison_rows=comparison_rows,
        baseline_rows=baseline_rows,
        sample_size=sample_size,
        seed=seed,
    ):
        prompt = build_llm_belief_judge_prompt(
            gt_belief=str(item.get("gt_belief") or ""),
            agent_belief=str(item.get("matched_agent_belief") or ""),
            diagnosis_context=str(item.get("ground_truth") or ""),
        )
        judge_obj, meta = generate_json(
            prompt=prompt,
            schema_name="belief_param_search_judge",
            model_cfg=model_cfg,
            system_prompt=LLM_JUDGE_SYSTEM_PROMPT,
        )
        score = None
        reason = ""
        if judge_obj is not None:
            raw_score = judge_obj.get("score")
            if isinstance(raw_score, (int, float)):
                score = int(raw_score)
            reason = str(judge_obj.get("reason") or "")

        if score is None:
            verdict = "wrong_match"
        elif score >= 4:
            verdict = "correct_match"
        elif score == 3:
            verdict = "partial_match"
        else:
            verdict = "wrong_match"
        row = dict(item)
        row.update(
            {
                "judge_score": score,
                "judge_verdict": verdict,
                "judge_reason": reason or str(meta.get("error_type") or ""),
            }
        )
        audit_rows.append(row)
    return audit_rows


def _run_command(cmd: List[str], cwd: Path) -> None:
    subprocess.run(cmd, check=True, cwd=str(cwd))


def _build_agent_trace_cmd(
    repo_root: Path | str,
    input_dir: Path | str,
    agent_dir: Path | str,
    case_ids_file: Path | str,
    config: Dict[str, Any],
    args: argparse.Namespace,
) -> List[str]:
    repo_root = Path(repo_root)
    cmd = [
        sys.executable,
        str(repo_root / "agent_trace" / "bdi_agent_trace_from_output_dir.py"),
        "--input_dir",
        str(input_dir),
        "--output_dir",
        str(agent_dir),
        "--extract_mode",
        args.extract_mode,
        "--verify_mode",
        args.verify_mode,
        "--model_config",
        args.model_config,
        "--case_ids_file",
        str(case_ids_file),
        "--quality_profile",
        config["quality_profile"],
        "--verify_quality_profile",
        config["verify_quality_profile"],
        "--max_beliefs_per_turn",
        str(config["max_beliefs_per_turn"]),
        "--belief_min_overlap",
        str(config["belief_min_overlap"]),
        "--evidence_context_top_k",
        str(config["evidence_context_top_k"]),
        "--candidate_top_k",
        str(config["candidate_top_k"]),
        "--support_labels",
        config["support_labels"],
        "--link_policy",
        config["link_policy"],
    ]
    if args.config_list_path:
        cmd.extend(["--config_list", args.config_list_path])
    if args.model_tag:
        cmd.extend(["--model_tag", args.model_tag])
    return cmd


def _run_config(
    repo_root: Path,
    input_dir: Path,
    output_root: Path,
    case_ids_file: Path,
    config: Dict[str, Any],
    args: argparse.Namespace,
    baseline_comparison_rows: Sequence[Dict],
) -> Dict[str, Any]:
    config_dir = output_root / config["name"]
    agent_dir = config_dir / "agent_traces"
    comparison_path = config_dir / "comparison.jsonl"
    case_metrics_path = config_dir / "gt_metrics_case.jsonl"
    summary_path = config_dir / "gt_metrics_summary.json"
    audit_path = config_dir / "judge_audit.jsonl"
    config_dir.mkdir(parents=True, exist_ok=True)

    agent_cmd = _build_agent_trace_cmd(
        repo_root=repo_root,
        input_dir=input_dir,
        agent_dir=agent_dir,
        case_ids_file=case_ids_file,
        config=config,
        args=args,
    )
    if args.dry_run:
        print("DRY RUN:", " ".join(agent_cmd))
    else:
        _run_command(agent_cmd, cwd=repo_root)

        run_bdi_comparison(
            gt_bdi_path=args.gt_bdi_path,
            agent_traces_path=str(agent_dir / "bdi_agent_traces_from_output.jsonl"),
            output_path=str(comparison_path),
            config_list_path=args.config_list_path,
            model_tag=args.model_tag,
            request_interval_sec=args.request_interval_sec,
        )

        evaluate_gt_metrics(
            agent_traces_path=str(agent_dir / "bdi_agent_traces_from_output.jsonl"),
            comparison_path=str(comparison_path),
            case_output_path=str(case_metrics_path),
            summary_output_path=str(summary_path),
        )

    audit_rows: List[Dict] = []
    if not args.dry_run and args.audit_model_tag:
        comparison_rows = _read_jsonl(comparison_path)
        audit_rows = audit_comparisons_with_llm(
            comparison_rows=comparison_rows,
            baseline_rows=baseline_comparison_rows,
            config_list_path=args.config_list_path,
            model_tag=args.audit_model_tag,
            sample_size=args.audit_sample_size,
            seed=args.seed,
            request_interval_sec=args.request_interval_sec,
        )
        write_jsonl(str(audit_path), audit_rows)

    result = summarize_search_result(
        config_name=config["name"],
        case_metric_rows=_read_jsonl(case_metrics_path),
        extraction_rows=_read_jsonl(agent_dir / "bdi_extracted_from_output.jsonl"),
        audit_rows=audit_rows,
    )
    for key in (
        "quality_profile",
        "verify_quality_profile",
        "max_beliefs_per_turn",
        "belief_min_overlap",
        "evidence_context_top_k",
        "candidate_top_k",
        "support_labels",
        "link_policy",
    ):
        result[key] = config.get(key)
    return result


def _write_csv(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _selected_configs(names: Optional[str]) -> List[Dict[str, Any]]:
    if not names:
        return DEFAULT_PARAM_CONFIGS
    wanted = {name.strip() for name in names.split(",") if name.strip()}
    return [cfg for cfg in DEFAULT_PARAM_CONFIGS if cfg["name"] in wanted]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Agent belief parameter search.")
    parser.add_argument("--current_metrics", default="output/gt_bdi/gt_metrics_case.jsonl")
    parser.add_argument("--input_dir", default="output/MAC/inital/deepseek-chat/4-10/1")
    parser.add_argument("--output_root", default="output/gt_bdi/param_search")
    parser.add_argument("--gt_bdi_path", default="output/gt_bdi/gt_bdi.jsonl")
    parser.add_argument("--model_config", default="configs/bdi/model_provider.yaml")
    parser.add_argument("--config_list_path", default="configs/config_list.json")
    parser.add_argument("--model_tag", default="siliconflow-deepseek-v3.2-001")
    parser.add_argument("--audit_model_tag", default="")
    parser.add_argument("--extract_mode", choices=["rule", "llm"], default="llm")
    parser.add_argument("--verify_mode", choices=["lexical", "llm"], default="lexical")
    parser.add_argument("--per_bucket", type=int, default=10)
    parser.add_argument("--audit_sample_size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--request_interval_sec", type=float, default=0.0)
    parser.add_argument("--configs", default="")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    args.current_metrics = str((repo_root / args.current_metrics).resolve())
    args.input_dir = str((repo_root / args.input_dir).resolve())
    args.output_root = str((repo_root / args.output_root).resolve())
    args.gt_bdi_path = str((repo_root / args.gt_bdi_path).resolve())
    args.model_config = str((repo_root / args.model_config).resolve())
    args.config_list_path = str((repo_root / args.config_list_path).resolve())
    output_root = (repo_root / args.output_root).resolve()
    current_metrics = (repo_root / args.current_metrics).resolve()
    input_dir = (repo_root / args.input_dir).resolve()
    case_metric_rows = _read_jsonl(current_metrics)
    case_ids = select_pilot_case_ids(case_metric_rows, per_bucket=args.per_bucket)
    case_ids_file = output_root / "selected_case_ids.txt"
    _write_case_ids(case_ids_file, case_ids)

    results: List[Dict[str, Any]] = []
    baseline_rows: List[Dict] = []
    for config in _selected_configs(args.configs):
        result = _run_config(
            repo_root=repo_root,
            input_dir=input_dir,
            output_root=output_root,
            case_ids_file=case_ids_file,
            config=config,
            args=args,
            baseline_comparison_rows=baseline_rows,
        )
        results.append(result)
        if config["name"] == "baseline" and not args.dry_run:
            baseline_rows = _read_jsonl(output_root / config["name"] / "comparison.jsonl")

    write_json(str(output_root / "param_search_summary.json"), {"case_ids": case_ids, "results": results})
    _write_csv(output_root / "param_search_summary.csv", results)
    print(json.dumps({"case_ids": case_ids, "results": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
