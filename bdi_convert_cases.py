#!/usr/bin/env python3
"""CLI: convert raw dataset to BDI case JSONL."""

import argparse

from bdi_bench.case_converter import convert_cases
from bdi_bench.io_utils import maybe_write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert cases into BDI case records.")
    parser.add_argument("--input", required=True, help="Path to raw dataset JSON file.")
    parser.add_argument("--output", required=True, help="Path to output JSONL file.")
    parser.add_argument("--summary", default=None, help="Optional summary JSON output path.")
    args = parser.parse_args()

    summary = convert_cases(input_path=args.input, output_path=args.output)
    maybe_write_json(args.summary, summary)
    print(summary)


if __name__ == "__main__":
    main()

