#!/usr/bin/env python3
"""CLI: audit evidence bank quality and enforce hard gate."""

import argparse

from bdi_bench.evidence_bank_audit import build_evidence_bank_audit_report
from bdi_bench.io_utils import resolve_output_path
from bdi_bench.run_manifest import assert_manifest_artifact, update_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit evidence bank quality from case JSONL.")
    parser.add_argument("--cases", required=True, help="Path to BDI case JSONL.")
    parser.add_argument("--output", required=True, help="Path to quality report JSON.")
    parser.add_argument("--run_manifest", default=None, help="Optional run manifest JSON path.")
    parser.add_argument(
        "--hard_fail",
        dest="hard_fail",
        action="store_true",
        help="Exit with non-zero code when quality thresholds do not pass.",
    )
    parser.add_argument(
        "--no_hard_fail",
        dest="hard_fail",
        action="store_false",
        help="Do not fail even if thresholds are not met.",
    )
    parser.set_defaults(hard_fail=True)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files instead of auto-incrementing suffixes.",
    )
    args = parser.parse_args()

    output_path = resolve_output_path(args.output, avoid_overwrite=not args.overwrite)
    assert_manifest_artifact(args.run_manifest, "cases_path", args.cases)
    report = build_evidence_bank_audit_report(cases_path=args.cases, output_path=output_path)
    update_manifest(
        args.run_manifest,
        step="evidence_bank_audit",
        step_payload={
            "input": {"cases_path": args.cases},
            "artifacts": {"evidence_bank_quality_report_path": output_path},
            "params": {"hard_fail": args.hard_fail},
        },
    )
    print(report)
    if args.hard_fail and not bool(report.get("overall_pass")):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
