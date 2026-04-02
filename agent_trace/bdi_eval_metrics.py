#!/usr/bin/env python3
"""CLI: compute 16 BDI metrics from Agent-Dialogue sidecar traces."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bdi_bench.io_utils import resolve_output_path
from bdi_bench.metrics import evaluate_agent_traces
from bdi_bench.run_manifest import assert_manifest_artifact, update_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BDI metrics from agent-dialogue traces.")
    parser.add_argument("--agent_traces", required=True, help="Path to agent-dialogue trace JSONL.")
    parser.add_argument("--case_output", required=True, help="Path to case-level metrics JSONL output.")
    parser.add_argument("--summary_output", required=True, help="Path to summary metrics JSON output.")
    parser.add_argument("--run_manifest", default=None, help="Optional run manifest JSON path.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files instead of auto-incrementing suffixes.",
    )
    args = parser.parse_args()

    # 输出路径默认防覆盖
    case_output_path = resolve_output_path(args.case_output, avoid_overwrite=not args.overwrite)
    summary_output_path = resolve_output_path(args.summary_output, avoid_overwrite=not args.overwrite)

    # 若使用 run_manifest，确保输入 trace 与上一步记录一致
    assert_manifest_artifact(args.run_manifest, "agent_trace_path", args.agent_traces)

    # 主过程：agent sidecar trace -> 16 指标（case-level + summary）
    summary = evaluate_agent_traces(
        agent_traces_path=args.agent_traces,
        case_output_path=case_output_path,
        summary_output_path=summary_output_path,
    )

    # 回写 manifest，形成可审计的产物链路
    update_manifest(
        args.run_manifest,
        step="eval_metrics",
        step_payload={
            "input": {
                "agent_trace_path": args.agent_traces,
            },
            "artifacts": {
                "metrics_case_level_path": case_output_path,
                "metrics_summary_path": summary_output_path,
            },
            "params": {},
        },
    )
    print(summary)


if __name__ == "__main__":
    main()
