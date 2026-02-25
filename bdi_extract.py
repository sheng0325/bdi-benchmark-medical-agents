#!/usr/bin/env python3
"""CLI: sidecar extract belief/desire/intention from normalized turns."""

import argparse

from bdi_bench.extractor import extract_turn_bdi
from bdi_bench.io_utils import maybe_write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract BDI fields from normalized turns.")
    parser.add_argument("--raw_traces", required=True, help="Path to normalized raw trace JSONL.")
    parser.add_argument("--cases", required=True, help="Path to BDI case JSONL.")
    parser.add_argument("--output", required=True, help="Path to output extracted JSONL.")
    parser.add_argument("--summary", default=None, help="Optional summary JSON output path.")
    args = parser.parse_args()

    summary = extract_turn_bdi(
        raw_traces_path=args.raw_traces,
        case_jsonl_path=args.cases,
        output_path=args.output,
    )
    maybe_write_json(args.summary, summary)
    print(summary)


if __name__ == "__main__":
    main()

