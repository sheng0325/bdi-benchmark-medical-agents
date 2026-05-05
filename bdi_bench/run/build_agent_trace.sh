#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CLI="$REPO_ROOT/agent_trace/bdi_build_agent_trace.py"

# 对话的path
VERIFIED_PATH="data/pilot_bdi_verified_llm_v1_001_trace_sim.jsonl"
CASES_PATH="PLACEHOLDER_cases.jsonl"
OUTPUT_PATH="data/pilot_bdi_verified_llm_v1_001_trace_sim.jsonl"
SUMMARY_PATH="PLACEHOLDER_summary.json"
SUPPORT_LABELS="supported"

python "$CLI" \
  --verified "$VERIFIED_PATH" \
  --cases "$CASES_PATH" \
  --output "$OUTPUT_PATH" \
  --support_labels "$SUPPORT_LABELS" \
  --summary "$SUMMARY_PATH"