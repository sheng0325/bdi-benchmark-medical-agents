#!/usr/bin/env python3
"""Run pilot parameter grid search for A/B tracks."""

import argparse
import itertools
import json
import os
import subprocess
from typing import Dict, List, Tuple

from bdi_bench.io_utils import ensure_parent_dir, write_json


def _run_cmd(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError("Command failed (code={}): {}".format(proc.returncode, " ".join(cmd)))


def _parse_float_list(text: str) -> List[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _parse_int_list(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def _as_float(value) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def _objective_score(quality_metrics: Dict) -> Tuple[float, float]:
    evidence_link_rate = _as_float(quality_metrics.get("evidence_link_rate"))
    unsupported_rate = _as_float(quality_metrics.get("unsupported_belief_rate"))
    belief_avg = _as_float(quality_metrics.get("belief_avg_per_turn"))
    belief_avg_norm = min(belief_avg / 7.0, 1.0)
    score = 0.45 * evidence_link_rate + 0.30 * belief_avg_norm + 0.25 * (1.0 - unsupported_rate)
    return score, belief_avg_norm


def _constraint_pass(quality_metrics: Dict) -> Dict[str, bool]:
    return {
        "evidence_link_rate": _as_float(quality_metrics.get("evidence_link_rate")) >= 0.82,
        "belief_avg_per_turn": _as_float(quality_metrics.get("belief_avg_per_turn")) >= 5.5,
        "unsupported_belief_rate": _as_float(quality_metrics.get("unsupported_belief_rate")) <= 0.28,
        "belief_drop_rate": _as_float(quality_metrics.get("belief_drop_rate")) <= 0.22,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot grid search for A/B tracks.")
    parser.add_argument("--raw_traces", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--model_config", default="configs/bdi/model_provider.yaml")
    parser.add_argument("--max_cases", type=int, default=30)
    parser.add_argument("--track", choices=["A", "B"], default="A")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--belief_min_overlap_list", default=None)
    parser.add_argument("--max_beliefs_per_turn_list", default=None)
    parser.add_argument("--candidate_top_k_list", default=None)
    parser.add_argument("--max_trials", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.track == "A":
        out_dir = args.out_dir or "reports/pilot_grid_A"
        belief_min_overlap_list = _parse_float_list(args.belief_min_overlap_list or "0.36,0.38,0.40,0.42")
        max_beliefs_per_turn_list = _parse_int_list(args.max_beliefs_per_turn_list or "5,6,7")
        candidate_top_k_list = _parse_int_list(args.candidate_top_k_list or "10,12")
        quality_profile = "eval_balanced"
        link_policy = "strict"
        artifact_suffix = "eval_A"
    else:
        out_dir = args.out_dir or "reports/pilot_grid_B"
        belief_min_overlap_list = _parse_float_list(args.belief_min_overlap_list or "0.35,0.40,0.45")
        max_beliefs_per_turn_list = _parse_int_list(args.max_beliefs_per_turn_list or "4,5,6")
        candidate_top_k_list = _parse_int_list(args.candidate_top_k_list or "8,10,12")
        quality_profile = "high_linkage"
        link_policy = "trace"
        artifact_suffix = "audit_B"

    combos = list(
        itertools.product(
            belief_min_overlap_list,
            max_beliefs_per_turn_list,
            candidate_top_k_list,
        )
    )
    if args.max_trials > 0:
        combos = combos[: args.max_trials]

    os.makedirs(out_dir, exist_ok=True)
    trial_results = []

    for idx, (belief_min_overlap, max_beliefs, candidate_top_k) in enumerate(combos, start=1):
        tag = "trial_{:03d}_{}_bo{}_mb{}_ck{}".format(
            idx,
            artifact_suffix,
            str(belief_min_overlap).replace(".", ""),
            max_beliefs,
            candidate_top_k,
        )
        extracted_path = os.path.join(out_dir, "{}_extracted.jsonl".format(tag))
        verified_path = os.path.join(out_dir, "{}_verified.jsonl".format(tag))
        quality_path = os.path.join(out_dir, "{}_quality.json".format(tag))
        extract_summary = os.path.join(out_dir, "{}_extract_summary.json".format(tag))
        verify_summary = os.path.join(out_dir, "{}_verify_summary.json".format(tag))
        manifest_path = os.path.join(out_dir, "{}_manifest.json".format(tag))

        cmd_extract = [
            "python",
            "bdi_extract.py",
            "--mode",
            "llm",
            "--quality_profile",
            quality_profile,
            "--model_config",
            args.model_config,
            "--raw_traces",
            args.raw_traces,
            "--cases",
            args.cases,
            "--output",
            extracted_path,
            "--summary",
            extract_summary,
            "--max_cases",
            str(args.max_cases),
            "--belief_min_overlap",
            str(belief_min_overlap),
            "--max_beliefs_per_turn",
            str(max_beliefs),
            "--evidence_context_top_k",
            "12",
            "--run_manifest",
            manifest_path,
        ]
        cmd_verify = [
            "python",
            "bdi_ground_verify.py",
            "--mode",
            "llm",
            "--quality_profile",
            quality_profile,
            "--link_policy",
            link_policy,
            "--model_config",
            args.model_config,
            "--extracted",
            extracted_path,
            "--cases",
            args.cases,
            "--output",
            verified_path,
            "--summary",
            verify_summary,
            "--max_cases",
            str(args.max_cases),
            "--candidate_top_k",
            str(candidate_top_k),
            "--run_manifest",
            manifest_path,
        ]
        cmd_audit = [
            "python",
            "bdi_audit_report.py",
            "--verified",
            verified_path,
            "--output",
            quality_path,
            "--run_manifest",
            manifest_path,
        ]
        if args.overwrite:
            cmd_extract.append("--overwrite")
            cmd_verify.append("--overwrite")
            cmd_audit.append("--overwrite")

        _run_cmd(cmd_extract)
        _run_cmd(cmd_verify)
        _run_cmd(cmd_audit)

        quality = json.load(open(quality_path, "r", encoding="utf-8"))
        qm = quality.get("quality_metrics", {})
        objective, belief_avg_norm = _objective_score(qm)
        if args.track == "A":
            constraints = _constraint_pass(qm)
            constraint_pass = all(constraints.values())
        else:
            constraints = {
                "evidence_link_rate": bool((quality.get("threshold_pass") or {}).get("evidence_link_rate")),
                "schema_valid_rate": bool((quality.get("threshold_pass") or {}).get("schema_valid_rate")),
                "unsupported_belief_computable_rate": bool(
                    (quality.get("threshold_pass") or {}).get("unsupported_belief_computable_rate")
                ),
            }
            constraint_pass = all(constraints.values())
        result = {
            "trial_tag": tag,
            "track": args.track,
            "quality_profile": quality_profile,
            "link_policy": link_policy,
            "belief_min_overlap": belief_min_overlap,
            "max_beliefs_per_turn": max_beliefs,
            "candidate_top_k": candidate_top_k,
            "evidence_link_rate": qm.get("evidence_link_rate"),
            "belief_avg_per_turn": qm.get("belief_avg_per_turn"),
            "unsupported_belief_rate": qm.get("unsupported_belief_rate"),
            "belief_drop_rate": qm.get("belief_drop_rate"),
            "belief_avg_norm": belief_avg_norm,
            "objective_score": objective,
            "constraint_checks": constraints,
            "constraint_pass": constraint_pass,
            "unsupported_belief_computable_rate": qm.get("unsupported_belief_computable_rate"),
            "schema_valid_rate": qm.get("schema_valid_rate"),
            "threshold_pass": quality.get("threshold_pass"),
            "quality_report_path": quality_path,
            "manifest_path": manifest_path,
            "selected_for_full_run": False,
        }
        trial_results.append(result)

    trial_results.sort(
        key=lambda x: (bool(x.get("constraint_pass")), _as_float(x.get("objective_score"))),
        reverse=True,
    )
    selected_candidates = [r for r in trial_results if r.get("constraint_pass")]
    if not selected_candidates:
        selected_candidates = trial_results
    for row in selected_candidates[:3]:
        row["selected_for_full_run"] = True

    best = trial_results[0] if trial_results else None

    summary = {
        "version": "bdi_pilot_grid_v1",
        "track": args.track,
        "quality_profile": quality_profile,
        "link_policy": link_policy,
        "total_trials": len(trial_results),
        "best_trial": best,
        "trials": trial_results,
    }
    summary_path = os.path.join(out_dir, "grid_summary.json")
    ensure_parent_dir(summary_path)
    write_json(summary_path, summary)
    print(summary)


if __name__ == "__main__":
    main()
