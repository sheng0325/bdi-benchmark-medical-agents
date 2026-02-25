#!/usr/bin/env python3
"""CLI: verify extracted beliefs against evidence bank."""

import argparse

from bdi_bench.io_utils import maybe_write_json
from bdi_bench.verifier import verify_grounding


def main() -> None:
    parser = argparse.ArgumentParser(description="Ground and verify extracted beliefs.")
    parser.add_argument("--extracted", required=True, help="Path to extracted BDI JSONL.")
    parser.add_argument("--cases", required=True, help="Path to BDI case JSONL.")
    parser.add_argument("--output", required=True, help="Path to verified output JSONL.")
    parser.add_argument("--support_tau", type=float, default=0.70, help="Threshold for supported belief.")
    parser.add_argument("--partial_tau", type=float, default=0.40, help="Threshold for partial support.")
    parser.add_argument("--summary", default=None, help="Optional summary JSON output path.")
    args = parser.parse_args()

    summary = verify_grounding(
        extracted_path=args.extracted,
        case_jsonl_path=args.cases,
        output_path=args.output,
        support_tau=args.support_tau,
        partial_tau=args.partial_tau,
    )
    maybe_write_json(args.summary, summary)
    print(summary)


if __name__ == "__main__":
    main()

