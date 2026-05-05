#!/usr/bin/env python3
"""CLI: verify extracted beliefs against evidence bank."""

import argparse

from bdi_bench.io_utils import maybe_write_json, resolve_output_path
from bdi_bench.llm_client import load_model_config
from bdi_bench.llm_verifier import verify_grounding_llm
from bdi_bench.run_manifest import assert_manifest_artifact, update_manifest
from bdi_bench.verifier import verify_grounding


def main() -> None:
    parser = argparse.ArgumentParser(description="Ground and verify extracted beliefs.")
    parser.add_argument("--extracted", required=True, help="Path to extracted BDI JSONL.")
    parser.add_argument("--cases", required=True, help="Path to BDI case JSONL.")
    parser.add_argument("--output", required=True, help="Path to verified output JSONL.")
    parser.add_argument(
        "--mode",
        choices=["lexical", "llm"],
        default="llm",
        help="Verification mode. 'llm' uses API semantic verifier; 'lexical' uses baseline lexical scorer.",
    )
    parser.add_argument(
        "--model_config",
        default="configs/bdi/model_provider.yaml",
        help="Path to LLM provider config (yaml/json). Used when --mode llm.",
    )
    parser.add_argument(
        "--quality_profile",
        choices=["balanced", "high_precision", "high_linkage", "eval_balanced"],
        default="high_linkage",
        help="Verification quality profile.",
    )
    parser.add_argument("--support_tau", type=float, default=0.70, help="Threshold for supported belief.")
    parser.add_argument("--partial_tau", type=float, default=0.40, help="Threshold for partial support.")
    parser.add_argument(
        "--candidate_top_k",
        type=int,
        default=None,
        help="Number of candidate evidence snippets for LLM verification.",
    )
    parser.add_argument("--max_retries", type=int, default=3, help="Max API retries per belief in llm mode.")
    parser.add_argument(
        "--link_policy",
        choices=["strict", "trace"],
        default="trace",
        help="Evidence linking policy. 'trace' always keeps top-1 evidence id when candidates exist.",
    )
    parser.add_argument(
        "--max_cases",
        type=int,
        default=0,
        help="Pilot mode: process only first N unique case_ids (0 means all).",
    )
    parser.add_argument("--run_manifest", default=None, help="Optional run manifest JSON path.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files instead of auto-incrementing suffixes.",
    )
    parser.add_argument("--summary", default=None, help="Optional summary JSON output path.")
    args = parser.parse_args()
    output_path = resolve_output_path(args.output, avoid_overwrite=not args.overwrite)
    summary_path = (
        resolve_output_path(args.summary, avoid_overwrite=not args.overwrite)
        if args.summary
        else None
    )
    assert_manifest_artifact(args.run_manifest, "extracted_path", args.extracted)
    assert_manifest_artifact(args.run_manifest, "cases_path", args.cases)

    if args.mode == "lexical":
        summary = verify_grounding(
            extracted_path=args.extracted,
            case_jsonl_path=args.cases,
            output_path=output_path,
            support_tau=args.support_tau,
            partial_tau=args.partial_tau,
        )
        summary["link_policy"] = "strict"
    else:
        profile_defaults = {
            "balanced": {
                "candidate_top_k": 5,
            },
            "high_precision": {
                "candidate_top_k": 8,
            },
            "high_linkage": {
                "candidate_top_k": 10,
            },
            "eval_balanced": {
                "candidate_top_k": 10,
            },
        }
        profile = profile_defaults[args.quality_profile]
        candidate_top_k = args.candidate_top_k if args.candidate_top_k is not None else profile["candidate_top_k"]

        llm_cfg = load_model_config(args.model_config)
        summary = verify_grounding_llm(
            extracted_path=args.extracted,
            case_jsonl_path=args.cases,
            output_path=output_path,
            llm_cfg=llm_cfg,
            support_tau=args.support_tau,
            partial_tau=args.partial_tau,
            candidate_top_k=candidate_top_k,
            max_retries=args.max_retries,
            max_cases=args.max_cases,
            link_policy=args.link_policy,
        )
        summary["quality_profile"] = args.quality_profile
        summary["link_policy"] = args.link_policy

    update_manifest(
        args.run_manifest,
        step="verify",
        step_payload={
            "input": {
                "extracted_path": args.extracted,
                "cases_path": args.cases,
            },
            "artifacts": {
                "verified_path": output_path,
                "verify_summary_path": summary_path,
            },
            "params": {
                "mode": args.mode,
                "quality_profile": args.quality_profile,
                "support_tau": args.support_tau,
                "partial_tau": args.partial_tau,
                "candidate_top_k": args.candidate_top_k,
                "max_retries": args.max_retries,
                "max_cases": args.max_cases,
                "link_policy": args.link_policy,
            },
        },
    )
    maybe_write_json(summary_path, summary)
    print(summary)


if __name__ == "__main__":
    main()
