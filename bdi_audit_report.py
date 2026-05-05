#!/usr/bin/env python3
"""CLI: generate extraction quality audit report."""

import argparse

from bdi_bench.audit import build_audit_report
from bdi_bench.io_utils import resolve_output_path
from bdi_bench.run_manifest import assert_manifest_artifact, update_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate BDI extraction audit report.")
    parser.add_argument("--verified", required=True, help="Path to verified BDI JSONL.")
    parser.add_argument("--output", required=True, help="Path to quality report JSON.")
    parser.add_argument("--run_manifest", default=None, help="Optional run manifest JSON path.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files instead of auto-incrementing suffixes.",
    )
    args = parser.parse_args()

    output_path = resolve_output_path(args.output, avoid_overwrite=not args.overwrite)
    assert_manifest_artifact(args.run_manifest, "verified_path", args.verified)
    report = build_audit_report(verified_path=args.verified, output_path=output_path)
    update_manifest(
        args.run_manifest,
        step="audit",
        step_payload={
            "input": {"verified_path": args.verified},
            "artifacts": {"audit_report_path": output_path},
            "params": {},
        },
    )
    print(report)


if __name__ == "__main__":
    main()
