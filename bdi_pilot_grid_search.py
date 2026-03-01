#!/usr/bin/env python3
"""Run pilot parameter grid search for evidence-link optimization."""

import argparse
import itertools
import json
import os
import subprocess
from typing import Dict, List

from bdi_bench.io_utils import ensure_parent_dir, write_json


def _run_cmd(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError("Command failed (code={}): {}".format(proc.returncode, " ".join(cmd)))


def _parse_float_list(text: str) -> List[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _parse_int_list(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot grid search for high evidence_link_rate.")
    parser.add_argument("--raw_traces", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--model_config", default="configs/bdi/model_provider.yaml")
    parser.add_argument("--max_cases", type=int, default=30)
    parser.add_argument("--out_dir", default="reports/pilot_grid")
    parser.add_argument("--belief_min_overlap_list", default="0.35,0.40,0.45")
    parser.add_argument("--max_beliefs_per_turn_list", default="4,5,6")
    parser.add_argument("--candidate_top_k_list", default="8,10,12")
    parser.add_argument("--max_trials", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    belief_min_overlap_list = _parse_float_list(args.belief_min_overlap_list)
    max_beliefs_per_turn_list = _parse_int_list(args.max_beliefs_per_turn_list)
    candidate_top_k_list = _parse_int_list(args.candidate_top_k_list)

    combos = list(
        itertools.product(
            belief_min_overlap_list,
            max_beliefs_per_turn_list,
            candidate_top_k_list,
        )
    )
    combos = combos[: max(0, args.max_trials)]

    os.makedirs(args.out_dir, exist_ok=True)
    trial_results = []

    for idx, (belief_min_overlap, max_beliefs, candidate_top_k) in enumerate(combos, start=1):
        tag = "trial_{:03d}_bo{}_mb{}_ck{}".format(
            idx,
            str(belief_min_overlap).replace(".", ""),
            max_beliefs,
            candidate_top_k,
        )
        extracted_path = os.path.join(args.out_dir, "{}_extracted.jsonl".format(tag))
        verified_path = os.path.join(args.out_dir, "{}_verified.jsonl".format(tag))
        quality_path = os.path.join(args.out_dir, "{}_quality.json".format(tag))
        extract_summary = os.path.join(args.out_dir, "{}_extract_summary.json".format(tag))
        verify_summary = os.path.join(args.out_dir, "{}_verify_summary.json".format(tag))
        manifest_path = os.path.join(args.out_dir, "{}_manifest.json".format(tag))

        cmd_extract = [
            "python",
            "bdi_extract.py",
            "--mode",
            "llm",
            "--quality_profile",
            "high_linkage",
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
            "high_linkage",
            "--link_policy",
            "trace",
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
        result = {
            "trial_tag": tag,
            "belief_min_overlap": belief_min_overlap,
            "max_beliefs_per_turn": max_beliefs,
            "candidate_top_k": candidate_top_k,
            "evidence_link_rate": qm.get("evidence_link_rate"),
            "unsupported_belief_computable_rate": qm.get("unsupported_belief_computable_rate"),
            "schema_valid_rate": qm.get("schema_valid_rate"),
            "threshold_pass": quality.get("threshold_pass"),
            "quality_report_path": quality_path,
            "manifest_path": manifest_path,
        }
        trial_results.append(result)

    trial_results.sort(key=lambda x: x.get("evidence_link_rate") or 0.0, reverse=True)
    best = trial_results[0] if trial_results else None

    summary = {
        "version": "bdi_pilot_grid_v1",
        "total_trials": len(trial_results),
        "best_trial": best,
        "trials": trial_results,
    }
    summary_path = os.path.join(args.out_dir, "grid_summary.json")
    ensure_parent_dir(summary_path)
    write_json(summary_path, summary)
    print(summary)


if __name__ == "__main__":
    main()
