#!/bin/bash
set -e

# ======================================================================
# v2 lightweight conversation trace builder
# ======================================================================
# This script reads raw *_conversation.json files and builds lightweight trace
# rows for v2 reasoning-step extraction. It does not run v1 atomic belief
# extraction and therefore does not apply MAX_BELIEFS_PER_TURN-style limits.
# ======================================================================

INPUT_DIR="${INPUT_DIR:-output/MAC/inital/deepseek-chat/4-10/1}"
BDI_CASES_PATH="${BDI_CASES_PATH:-}"
CASE_IDS_FILE="${CASE_IDS_FILE:-}"
STAGE_FILTER="${STAGE_FILTER:-}"

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BDI_CASES_PATH="${BDI_CASES_PATH:-${PROJECT_ROOT}/data/bdi_cases.jsonl}"
OUTPUT_PATH="${OUTPUT_PATH:-${PROJECT_ROOT}/output/agent_conversation_trace/agent_conversation_traces.jsonl}"

mkdir -p "$(dirname "$OUTPUT_PATH")"
cd "$PROJECT_ROOT"

python3 -m bdi_bench.agent_conversation_trace \
  --input_dir "$INPUT_DIR" \
  --bdi_cases_path "$BDI_CASES_PATH" \
  --output_path "$OUTPUT_PATH" \
  --case_ids_file "$CASE_IDS_FILE" \
  --stage_filter "$STAGE_FILTER"
