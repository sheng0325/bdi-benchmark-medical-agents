#!/usr/bin/env python3
"""CLI: convert raw dataset to BDI case JSONL."""

import argparse

from bdi_bench.case_converter import convert_cases
from bdi_bench.io_utils import maybe_write_json, resolve_output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert cases into BDI case records.")
    parser.add_argument("--input", required=True, help="Path to raw dataset JSON file.")
    parser.add_argument("--output", required=True, help="Path to output JSONL file.")
    parser.add_argument("--summary", default=None, help="Optional summary JSON output path.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files instead of auto-incrementing suffixes.",
    )
    args = parser.parse_args()

    output_path = resolve_output_path(args.output, avoid_overwrite=not args.overwrite)
    summary_path = (
        resolve_output_path(args.summary, avoid_overwrite=not args.overwrite)
        if args.summary
        else None
    )
    summary = convert_cases(input_path=args.input, output_path=output_path)
    maybe_write_json(summary_path, summary)
    print(summary)


if __name__ == "__main__":
    main()
