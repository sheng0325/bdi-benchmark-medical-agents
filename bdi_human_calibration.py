#!/usr/bin/env python3
"""CLI: compute human-vs-LLM calibration metrics for BDI extraction."""

import argparse

from bdi_bench.calibration import run_human_calibration
from bdi_bench.io_utils import resolve_output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Human-vs-LLM calibration report.")
    parser.add_argument("--human_labels", required=True, help="JSONL with human labels.")
    parser.add_argument("--predicted", required=True, help="Predicted verified JSONL.")
    parser.add_argument("--output_report", required=True, help="Output calibration report JSON.")
    parser.add_argument(
        "--output_disagreements",
        required=True,
        help="Output disagreements JSONL.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files instead of auto-incrementing suffixes.",
    )
    args = parser.parse_args()

    report_path = resolve_output_path(args.output_report, avoid_overwrite=not args.overwrite)
    disagreements_path = resolve_output_path(args.output_disagreements, avoid_overwrite=not args.overwrite)
    report = run_human_calibration(
        human_labels_path=args.human_labels,
        predicted_verified_path=args.predicted,
        output_report_path=report_path,
        output_disagreement_path=disagreements_path,
    )
    print(report)


if __name__ == "__main__":
    main()
