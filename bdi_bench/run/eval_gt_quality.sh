#!/bin/bash

set -e

RUN_ROOT="${RUN_ROOT:-}"
RUN_ID="${RUN_ID:-}"
STAGE_NAME="${STAGE_NAME:-gt_proxy}"
SUMMARY_PATH="${SUMMARY_PATH:-}"
LOG_PATH="${LOG_PATH:-}"
STATUS_PATH="${STATUS_PATH:-}"
SPLIT_NAME="${SPLIT_NAME:-}"
CASE_IDS_FILE="${CASE_IDS_FILE:-}"
HARD_FAIL_POLICY="${HARD_FAIL_POLICY:-zero_score}"
GT_PROXY_JUDGE_MODE="${GT_PROXY_JUDGE_MODE:-rule_only}"
JUDGE_MODEL_TAG="${JUDGE_MODEL_TAG:-}"
JUDGE_REQUEST_INTERVAL="${JUDGE_REQUEST_INTERVAL:-0}"
JUDGE_MAX_RETRIES="${JUDGE_MAX_RETRIES:-3}"
JUDGE_TEMPERATURE="${JUDGE_TEMPERATURE:-0.0}"
MAX_BELIEFS="${MAX_BELIEFS:-30}"
BATCH_ID="${BATCH_ID:-}"
BATCH_START="${BATCH_START:-0}"
BATCH_SIZE="${BATCH_SIZE:-0}"

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BDI_CASES_PATH="${BDI_CASES_PATH:-${PROJECT_ROOT}/data/bdi_cases.jsonl}"
CONFIG_LIST_PATH="${CONFIG_LIST_PATH:-${PROJECT_ROOT}/configs/config_list.json}"
if [ -n "$RUN_ROOT" ]; then
    GT_BDI_PATH="${GT_BDI_PATH:-${RUN_ROOT}/gt_extract/gt_bdi.jsonl}"
    if [ -n "$BATCH_ID" ]; then
        OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/gt_proxy/judge_batches/batch_${BATCH_ID}}"
    else
        OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/gt_proxy}"
    fi
else
    GT_BDI_PATH="${GT_BDI_PATH:-${PROJECT_ROOT}/output/gt_bdi/gt_bdi.jsonl}"
    OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/output/gt_proxy}"
fi

HARD_CHECKS_PATH="${HARD_CHECKS_PATH:-${OUTPUT_DIR}/hard_checks.jsonl}"
CASE_OUTPUT_PATH="${CASE_OUTPUT_PATH:-${OUTPUT_DIR}/quality_case.jsonl}"
SUMMARY_PATH="${SUMMARY_PATH:-${OUTPUT_DIR}/quality_summary.json}"

mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "评估 GT Quality Proxy"
echo "=========================================="
echo "Run Root:         ${RUN_ROOT:-无}"
echo "Run ID:           ${RUN_ID:-无}"
echo "Stage Name:       $STAGE_NAME"
echo "Split Name:       ${SPLIT_NAME:-无}"
echo "Case IDs File:    ${CASE_IDS_FILE:-无}"
echo "Judge Mode:       $GT_PROXY_JUDGE_MODE"
echo "Judge Model Tag:  ${JUDGE_MODEL_TAG:-无}"
echo "Judge Interval:   ${JUDGE_REQUEST_INTERVAL}s"
echo "Judge Retries:    $JUDGE_MAX_RETRIES"
echo "Judge Temp:       $JUDGE_TEMPERATURE"
echo "Max Beliefs:      $MAX_BELIEFS"
echo "Batch ID:         ${BATCH_ID:-无}"
echo "Batch Start:      $BATCH_START"
echo "Batch Size:       $BATCH_SIZE"
echo "BDI Cases:        $BDI_CASES_PATH"
echo "GT BDI:           $GT_BDI_PATH"
echo "Hard Checks:      $HARD_CHECKS_PATH"
echo "Case Output:      $CASE_OUTPUT_PATH"
echo "Summary Output:   $SUMMARY_PATH"
echo "Config List:      $CONFIG_LIST_PATH"
echo "=========================================="

python3 -m bdi_bench.gt_quality_eval \
    --bdi_cases "$BDI_CASES_PATH" \
    --gt_bdi "$GT_BDI_PATH" \
    --hard_checks_output "$HARD_CHECKS_PATH" \
    --case_output "$CASE_OUTPUT_PATH" \
    --summary_output "$SUMMARY_PATH" \
    --hard_fail_policy "$HARD_FAIL_POLICY" \
    --judge_mode "$GT_PROXY_JUDGE_MODE" \
    --config_list_path "$CONFIG_LIST_PATH" \
    --judge_model_tag "$JUDGE_MODEL_TAG" \
    --judge_request_interval "$JUDGE_REQUEST_INTERVAL" \
    --judge_max_retries "$JUDGE_MAX_RETRIES" \
    --judge_temperature "$JUDGE_TEMPERATURE" \
    --max_beliefs "$MAX_BELIEFS" \
    --case_ids_file "$CASE_IDS_FILE" \
    --batch_start "$BATCH_START" \
    --batch_size "$BATCH_SIZE"
