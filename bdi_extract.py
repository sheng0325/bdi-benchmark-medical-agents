#!/usr/bin/env python3
"""CLI: sidecar extract belief/desire/intention from normalized turns."""

import argparse

from bdi_bench.extractor import extract_turn_bdi
from bdi_bench.io_utils import maybe_write_json, resolve_output_path
from bdi_bench.llm_client import load_model_config
from bdi_bench.llm_extractor import extract_turn_bdi_llm, extract_turn_bdi_llm_pooled
from bdi_bench.run_manifest import assert_manifest_artifact, update_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract BDI fields from normalized turns.")
    parser.add_argument("--raw_traces", required=True, help="Path to normalized raw trace JSONL.")
    parser.add_argument("--cases", required=True, help="Path to BDI case JSONL.")
    parser.add_argument("--output", required=True, help="Path to output extracted JSONL.")
    parser.add_argument(
        "--mode",
        choices=["rule", "llm"],
        default="llm",
        help="Extraction mode. 'llm' uses API sidecar extraction; 'rule' uses deterministic baseline.",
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
        help="Extraction quality profile.",
    )
    parser.add_argument("--chunk_chars", type=int, default=3500, help="Chunk size for long turn content.")
    parser.add_argument("--max_retries", type=int, default=3, help="Max API retries per chunk in llm mode.")
    parser.add_argument(
        "--llm_pool_mode",
        action="store_true",
        help="Use request-level API key pool for LLM extraction.",
    )
    parser.add_argument(
        "--config_list",
        default="configs/config_list.json",
        help="Config list used by --llm_pool_mode.",
    )
    parser.add_argument("--key_tag", action="append", default=[], help="API key tag for --llm_pool_mode.")
    parser.add_argument("--key_file_path", default=None, help="File containing API key tags for --llm_pool_mode.")
    parser.add_argument("--pool_checkpoint", default=None, help="JSONL checkpoint path for --llm_pool_mode.")
    parser.add_argument("--pool_task_max_attempts", type=int, default=5)
    parser.add_argument("--pool_retry_cooldown_initial", type=float, default=10.0)
    parser.add_argument("--pool_retry_cooldown_max", type=float, default=60.0)
    parser.add_argument("--pool_request_interval", type=float, default=0.5)
    parser.add_argument("--pool_progress_interval", type=float, default=10.0)
    parser.add_argument("--pool_log_path", default=None)
    parser.add_argument(
        "--belief_min_overlap",
        type=float,
        default=None,
        help="Hard filter threshold for belief-to-evidence lexical overlap.",
    )
    parser.add_argument(
        "--max_beliefs_per_turn",
        type=int,
        default=None,
        help="Maximum kept belief count per turn.",
    )
    parser.add_argument(
        "--evidence_context_top_k",
        type=int,
        default=None,
        help="Number of candidate evidence sentences injected into extraction prompt.",
    )
    parser.add_argument(
        "--filter_meta_beliefs",
        dest="filter_meta_beliefs",
        action="store_true",
        help="Filter meta/process beliefs that are not evidence-groundable.",
    )
    parser.add_argument(
        "--no_filter_meta_beliefs",
        dest="filter_meta_beliefs",
        action="store_false",
        help="Disable meta belief filtering.",
    )
    parser.set_defaults(filter_meta_beliefs=None)
    parser.add_argument(
        "--max_cases",
        type=int,
        default=0,
        help="Pilot mode: process only selected N case_ids (0 means all).",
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
    assert_manifest_artifact(args.run_manifest, "cases_path", args.cases)

    if args.mode == "rule":
        summary = extract_turn_bdi(
            raw_traces_path=args.raw_traces,
            case_jsonl_path=args.cases,
            output_path=output_path,
        )
    else:
        profile_defaults = {
            "balanced": {
                "belief_min_overlap": 0.0,
                "max_beliefs_per_turn": 10,
                "evidence_context_top_k": 8,
                "filter_meta_beliefs": True,
            },
            "high_precision": {
                "belief_min_overlap": 0.35,
                "max_beliefs_per_turn": 6,
                "evidence_context_top_k": 10,
                "filter_meta_beliefs": True,
            },
            "high_linkage": {
                "belief_min_overlap": 0.45,
                "max_beliefs_per_turn": 5,
                "evidence_context_top_k": 12,
                "filter_meta_beliefs": True,
            },
            "eval_balanced": {
                "belief_min_overlap": 0.38,
                "max_beliefs_per_turn": 7,
                "evidence_context_top_k": 12,
                "filter_meta_beliefs": True,
            },
        }
        profile = profile_defaults[args.quality_profile]
        belief_min_overlap = args.belief_min_overlap if args.belief_min_overlap is not None else profile["belief_min_overlap"]
        max_beliefs_per_turn = (
            args.max_beliefs_per_turn if args.max_beliefs_per_turn is not None else profile["max_beliefs_per_turn"]
        )
        evidence_context_top_k = (
            args.evidence_context_top_k if args.evidence_context_top_k is not None else profile["evidence_context_top_k"]
        )
        filter_meta_beliefs = (
            args.filter_meta_beliefs if args.filter_meta_beliefs is not None else profile["filter_meta_beliefs"]
        )

        if args.llm_pool_mode:
            summary = extract_turn_bdi_llm_pooled(
                raw_traces_path=args.raw_traces,
                case_jsonl_path=args.cases,
                output_path=output_path,
                config_list_path=args.config_list,
                key_tags=args.key_tag,
                key_file_path=args.key_file_path,
                checkpoint_path=args.pool_checkpoint,
                chunk_chars=args.chunk_chars,
                task_max_attempts=args.pool_task_max_attempts,
                retry_cooldown_initial=args.pool_retry_cooldown_initial,
                retry_cooldown_max=args.pool_retry_cooldown_max,
                request_interval_sec=args.pool_request_interval,
                progress_interval=args.pool_progress_interval,
                max_cases=args.max_cases,
                evidence_context_top_k=evidence_context_top_k,
                max_beliefs_per_turn=max_beliefs_per_turn,
                belief_min_overlap=belief_min_overlap,
                filter_meta_beliefs=filter_meta_beliefs,
                log_path=args.pool_log_path,
            )
        else:
            llm_cfg = load_model_config(args.model_config)
            summary = extract_turn_bdi_llm(
                raw_traces_path=args.raw_traces,
                case_jsonl_path=args.cases,
                output_path=output_path,
                llm_cfg=llm_cfg,
                chunk_chars=args.chunk_chars,
                max_retries=args.max_retries,
                max_cases=args.max_cases,
                evidence_context_top_k=evidence_context_top_k,
                max_beliefs_per_turn=max_beliefs_per_turn,
                belief_min_overlap=belief_min_overlap,
                filter_meta_beliefs=filter_meta_beliefs,
            )
        summary["quality_profile"] = args.quality_profile

    update_manifest(
        args.run_manifest,
        step="extract",
        step_payload={
            "input": {
                "raw_traces_path": args.raw_traces,
                "cases_path": args.cases,
            },
            "artifacts": {
                "extracted_path": output_path,
                "extract_summary_path": summary_path,
            },
            "params": {
                "mode": args.mode,
                "quality_profile": args.quality_profile,
                "max_cases": args.max_cases,
                "chunk_chars": args.chunk_chars,
                "max_retries": args.max_retries,
                "llm_pool_mode": args.llm_pool_mode,
            },
        },
    )
    maybe_write_json(summary_path, summary)
    print(summary)


if __name__ == "__main__":
    main()
