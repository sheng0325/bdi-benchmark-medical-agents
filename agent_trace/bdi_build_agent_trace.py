#!/usr/bin/env python3
"""CLI: build Agent-Dialogue BDI sidecar traces from verified turn records."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bdi_bench.agent_trace_builder import build_agent_traces
from bdi_bench.io_utils import maybe_write_json, resolve_output_path
from bdi_bench.run_manifest import assert_manifest_artifact, update_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Agent-Dialogue BDI traces from verified records.")
    parser.add_argument("--verified", required=True, help="Path to verified BDI JSONL.")
    parser.add_argument("--cases", required=True, help="Path to BDI case JSONL.")
    parser.add_argument("--output", required=True, help="Path to output agent-trace JSONL.")
    parser.add_argument(
        "--support_labels",
        default="supported",
        help="Comma-separated belief support labels to keep as beliefs_supported (default: supported).",
    )
    parser.add_argument("--summary", default=None, help="Optional summary JSON output path.")
    parser.add_argument("--run_manifest", default=None, help="Optional run manifest JSON path.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files instead of auto-incrementing suffixes.",
    )
    args = parser.parse_args()

    # 输出路径默认防覆盖：若同名文件存在，会自动加 _001/_002 后缀
    output_path = resolve_output_path(args.output, avoid_overwrite=not args.overwrite)
    summary_path = (
        resolve_output_path(args.summary, avoid_overwrite=not args.overwrite)
        if args.summary
        else None
    )

    # 若使用 run_manifest，校验输入与前序步骤产物对齐
    assert_manifest_artifact(args.run_manifest, "verified_path", args.verified)
    assert_manifest_artifact(args.run_manifest, "cases_path", args.cases)

    support_labels = [x.strip() for x in args.support_labels.split(",") if x.strip()]
    # 主过程：verified -> agent sidecar trace
    summary = build_agent_traces(
        verified_path=args.verified,
        case_jsonl_path=args.cases,
        output_path=output_path,
        support_labels=support_labels,
    )

    # 回写 manifest，便于全流程可追溯复现
    update_manifest(
        args.run_manifest,
        step="build_agent_trace",
        step_payload={
            "input": {
                "verified_path": args.verified,
                "cases_path": args.cases,
            },
            "artifacts": {
                "agent_trace_path": output_path,
                "agent_trace_summary_path": summary_path,
            },
            "params": {
                "support_labels": support_labels,
            },
        },
    )
    maybe_write_json(summary_path, summary)
    print(summary)


if __name__ == "__main__":
    main()
