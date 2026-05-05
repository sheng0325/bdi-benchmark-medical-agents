#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Usage:
#   bash example/bdi_agent_trace_extract.sh \
#     [verified_path] [cases_path] [output_path] [summary_path]
#
# Defaults:
#   verified_path = data/bdi_verified.jsonl
#   cases_path    = data/bdi_cases.jsonl
#   output_path   = data/bdi_agent_traces.jsonl
#   summary_path  = reports/bdi_agent_trace_summary_${REPORT_DATE:-YYYYMMDD}.json
#
# Optional env:
#   SUPPORT_LABELS=supported
#   REPORT_DATE=20260201

VERIFIED_PATH="${1:-data/bdi_verified.jsonl}"
CASES_PATH="${2:-data/bdi_cases.jsonl}"
OUTPUT_PATH="${3:-data/bdi_agent_traces.jsonl}"
DATE_TAG="${REPORT_DATE:-$(date +%Y%m%d)}"
SUMMARY_PATH="${4:-reports/bdi_agent_trace_summary_${DATE_TAG}.json}"
SUPPORT_LABELS="${SUPPORT_LABELS:-supported}"

python3 agent_trace/bdi_build_agent_trace.py \
  --verified "${VERIFIED_PATH}" \
  --cases "${CASES_PATH}" \
  --output "${OUTPUT_PATH}" \
  --summary "${SUMMARY_PATH}" \
  --support_labels "${SUPPORT_LABELS}" \
  --overwrite
