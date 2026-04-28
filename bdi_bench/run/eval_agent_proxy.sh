#!/bin/bash

set -e

RUN_ROOT="${RUN_ROOT:-}"
RUN_ID="${RUN_ID:-}"
STAGE_NAME="${STAGE_NAME:-agent_proxy}"
SUMMARY_PATH="${SUMMARY_PATH:-}"
LOG_PATH="${LOG_PATH:-}"
STATUS_PATH="${STATUS_PATH:-}"
SPLIT_NAME="${SPLIT_NAME:-}"
CASE_IDS_FILE="${CASE_IDS_FILE:-}"
AGENT_PROXY_JUDGE_MODE="${AGENT_PROXY_JUDGE_MODE:-hybrid}"
AGENT_JUDGE_MODEL_TAG="${AGENT_JUDGE_MODEL_TAG:-}"
AGENT_JUDGE_REQUEST_INTERVAL="${AGENT_JUDGE_REQUEST_INTERVAL:-0}"
AGENT_JUDGE_MAX_RETRIES="${AGENT_JUDGE_MAX_RETRIES:-3}"
AGENT_JUDGE_TEMPERATURE="${AGENT_JUDGE_TEMPERATURE:-0.0}"
AGENT_PROXY_HARD_FAIL_POLICY="${AGENT_PROXY_HARD_FAIL_POLICY:-zero_score}"
AGENT_PROXY_MAX_BELIEFS_PER_CASE="${AGENT_PROXY_MAX_BELIEFS_PER_CASE:-30}"
BATCH_ID="${BATCH_ID:-}"
BATCH_START="${BATCH_START:-0}"
BATCH_SIZE="${BATCH_SIZE:-0}"

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BDI_CASES_PATH="${BDI_CASES_PATH:-${PROJECT_ROOT}/data/bdi_cases.jsonl}"
CONFIG_LIST_PATH="${CONFIG_LIST_PATH:-${PROJECT_ROOT}/configs/config_list.json}"
if [ -n "$RUN_ROOT" ]; then
    VERIFIED_PATH="${VERIFIED_PATH:-${RUN_ROOT}/agent_extract/bdi_verified_from_output.jsonl}"
    AGENT_TRACES_PATH="${AGENT_TRACES_PATH:-${RUN_ROOT}/agent_extract/bdi_agent_traces_from_output.jsonl}"
    if [ -n "$BATCH_ID" ]; then
        OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/agent_proxy/judge_batches/batch_${BATCH_ID}}"
    else
        OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/agent_proxy}"
    fi
else
    VERIFIED_PATH="${VERIFIED_PATH:-${PROJECT_ROOT}/output/agent_traces_llm/bdi_verified_from_output.jsonl}"
    AGENT_TRACES_PATH="${AGENT_TRACES_PATH:-${PROJECT_ROOT}/output/agent_traces_llm/bdi_agent_traces_from_output.jsonl}"
    OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/output/agent_proxy}"
fi

SEMANTIC_CASE_OUTPUT="${SEMANTIC_CASE_OUTPUT:-${OUTPUT_DIR}/semantic_case.jsonl}"
SEMANTIC_SUMMARY_OUTPUT="${SEMANTIC_SUMMARY_OUTPUT:-${OUTPUT_DIR}/semantic_summary.json}"
AGENT_PROXY_CASE_OUTPUT="${AGENT_PROXY_CASE_OUTPUT:-${OUTPUT_DIR}/agent_proxy_case.jsonl}"
AGENT_PROXY_SUMMARY_OUTPUT="${AGENT_PROXY_SUMMARY_OUTPUT:-${OUTPUT_DIR}/agent_proxy_summary.json}"
SUMMARY_PATH="${SUMMARY_PATH:-${OUTPUT_DIR}/stage_summary.json}"

mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "评估 Agent Proxy"
echo "=========================================="
echo "Run Root:              ${RUN_ROOT:-无}"
echo "Run ID:                ${RUN_ID:-无}"
echo "Stage Name:            $STAGE_NAME"
echo "Split Name:            ${SPLIT_NAME:-无}"
echo "Case IDs File:         ${CASE_IDS_FILE:-无}"
echo "Judge Mode:            $AGENT_PROXY_JUDGE_MODE"
echo "Judge Model Tag:       ${AGENT_JUDGE_MODEL_TAG:-无}"
echo "Judge Interval:        ${AGENT_JUDGE_REQUEST_INTERVAL}s"
echo "Judge Retries:         $AGENT_JUDGE_MAX_RETRIES"
echo "Judge Temp:            $AGENT_JUDGE_TEMPERATURE"
echo "Hard Fail Policy:      $AGENT_PROXY_HARD_FAIL_POLICY"
echo "Max Beliefs/Case:      $AGENT_PROXY_MAX_BELIEFS_PER_CASE"
echo "Batch ID:              ${BATCH_ID:-无}"
echo "Batch Start:           $BATCH_START"
echo "Batch Size:            $BATCH_SIZE"
echo "BDI Cases:             $BDI_CASES_PATH"
echo "Verified Rows:         $VERIFIED_PATH"
echo "Agent Traces:          $AGENT_TRACES_PATH"
echo "Semantic Case Output:  $SEMANTIC_CASE_OUTPUT"
echo "Semantic Summary:      $SEMANTIC_SUMMARY_OUTPUT"
echo "Agent Proxy Case:      $AGENT_PROXY_CASE_OUTPUT"
echo "Agent Proxy Summary:   $AGENT_PROXY_SUMMARY_OUTPUT"
echo "Stage Summary:         $SUMMARY_PATH"
echo "=========================================="

python3 -m bdi_bench.agent_semantic_eval \
    --bdi_cases "$BDI_CASES_PATH" \
    --verified "$VERIFIED_PATH" \
    --agent_traces "$AGENT_TRACES_PATH" \
    --case_output "$SEMANTIC_CASE_OUTPUT" \
    --summary_output "$SEMANTIC_SUMMARY_OUTPUT" \
    --judge_mode "$AGENT_PROXY_JUDGE_MODE" \
    --config_list_path "$CONFIG_LIST_PATH" \
    --judge_model_tag "$AGENT_JUDGE_MODEL_TAG" \
    --judge_request_interval "$AGENT_JUDGE_REQUEST_INTERVAL" \
    --judge_max_retries "$AGENT_JUDGE_MAX_RETRIES" \
    --judge_temperature "$AGENT_JUDGE_TEMPERATURE" \
    --hard_fail_policy "$AGENT_PROXY_HARD_FAIL_POLICY" \
    --max_beliefs_per_case "$AGENT_PROXY_MAX_BELIEFS_PER_CASE" \
    --case_ids_file "$CASE_IDS_FILE" \
    --batch_start "$BATCH_START" \
    --batch_size "$BATCH_SIZE"

python3 -m bdi_bench.agent_proxy_eval \
    --verified "$VERIFIED_PATH" \
    --semantic_case "$SEMANTIC_CASE_OUTPUT" \
    --case_output "$AGENT_PROXY_CASE_OUTPUT" \
    --summary_output "$AGENT_PROXY_SUMMARY_OUTPUT"

python3 - <<'PY' "$SUMMARY_PATH" "$SEMANTIC_SUMMARY_OUTPUT" "$AGENT_PROXY_SUMMARY_OUTPUT" "$RUN_ROOT" "$RUN_ID" "$STAGE_NAME" "$SPLIT_NAME" "$CASE_IDS_FILE" "$STATUS_PATH" "$LOG_PATH" "$SEMANTIC_CASE_OUTPUT" "$AGENT_PROXY_CASE_OUTPUT"
import json
import sys
from pathlib import Path

summary_path = Path(sys.argv[1])
semantic_summary = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
proxy_summary = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
payload = {
    "run_root": sys.argv[4],
    "run_id": sys.argv[5],
    "stage_name": sys.argv[6],
    "split_name": sys.argv[7],
    "case_ids_file": sys.argv[8],
    "status_path": sys.argv[9],
    "log_path": sys.argv[10],
    "semantic_case_output": sys.argv[11],
    "agent_proxy_case_output": sys.argv[12],
    "semantic_summary": semantic_summary,
    "agent_proxy_summary": proxy_summary,
}
summary_path.parent.mkdir(parents=True, exist_ok=True)
summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2))
PY
