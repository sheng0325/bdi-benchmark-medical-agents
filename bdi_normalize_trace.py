#!/usr/bin/env python3
"""CLI: normalize raw conversation logs into turn-level records."""

import argparse

from bdi_bench.io_utils import maybe_write_json, resolve_output_path
from bdi_bench.trace_normalizer import normalize_traces


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize conversation logs for BDI extraction.")
    parser.add_argument("--input_dir", required=True, help="Root directory containing *_conversation.json files.")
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
    summary = normalize_traces(input_dir=args.input_dir, output_path=output_path)
    maybe_write_json(summary_path, summary)
    print(summary)


if __name__ == "__main__":
    main()
