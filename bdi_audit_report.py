#!/usr/bin/env python3
"""CLI: generate extraction quality audit report."""

import argparse

from bdi_bench.audit import build_audit_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate BDI extraction audit report.")
    parser.add_argument("--verified", required=True, help="Path to verified BDI JSONL.")
    parser.add_argument("--output", required=True, help="Path to quality report JSON.")
    args = parser.parse_args()

    report = build_audit_report(verified_path=args.verified, output_path=args.output)
    print(report)


if __name__ == "__main__":
    main()

