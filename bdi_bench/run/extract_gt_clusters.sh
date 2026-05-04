#!/bin/bash
set -e

# ======================================================================
# v2 GT cluster/desire/intention extraction
# ======================================================================
# This script extracts semantic GT records from data/bdi_cases.jsonl.
# Adjustable variables can be overridden from the command line, for example:
#   STAGE_FILTER=follow_up OUTPUT_PATH=... bash bdi_bench/run/extract_gt_clusters.sh
# In run_benchmark_v2.sh, these variables are filled automatically.
# ======================================================================

# MODEL_TAG: config tag from configs/config_list.json used in non-pool mode,
# and as fallback key tag in pool mode when no pool list is provided.
MODEL_TAG="${MODEL_TAG:-siliconflow-deepseek-v3.2-001}"
# TEMPERATURE=0 keeps GT semantic extraction deterministic as far as the
# provider allows. Raising it may create less reproducible GT clusters.
TEMPERATURE="${TEMPERATURE:-0.0}"
# MAX_OUTPUT_TOKENS: output budget for one case's clusters, desires, and
# intentions. Increase for very long clinical cases.
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-2000}"
# MAX_OUTPUT_TOKENS_CAP: adaptive retry ceiling when the API truncates JSON
# because the output hit the token limit. 0 means use the client default cap.
MAX_OUTPUT_TOKENS_CAP="${MAX_OUTPUT_TOKENS_CAP:-0}"
# REQUEST_INTERVAL / MAX_RETRIES / RETRY_COOLDOWN_* apply only to non-pool
# mode. In benchmark runs, the POOL_* values below normally control pacing.
REQUEST_INTERVAL="${REQUEST_INTERVAL:-60}"
MAX_RETRIES="${MAX_RETRIES:-5}"
RETRY_COOLDOWN_INITIAL="${RETRY_COOLDOWN_INITIAL:-30}"
RETRY_COOLDOWN_MAX="${RETRY_COOLDOWN_MAX:-300}"
# LIMIT=0 means all selected cases. Set a positive number for smoke tests.
LIMIT="${LIMIT:-0}"
# CASE_IDS_FILE: optional newline-delimited case_id allowlist. run_benchmark_v2.sh
# uses this to keep GT, agent traces, reasoning steps, and comparison on the
# same selected case subset.
CASE_IDS_FILE="${CASE_IDS_FILE:-}"
# STAGE_FILTER chooses which presentation stage is extracted.
# Use "inital" or "follow_up". Empty means no stage filter and can mix stages,
# which is usually not appropriate for separated initial/follow-up evaluation.
STAGE_FILTER="${STAGE_FILTER:-}"
# LLM_POOL_MODE=1 enables request-level API-key pooling. KEY_FILE_PATH can
# provide newline-delimited key/config tags; otherwise LLM_POOL_KEY_TAGS_STR
# should be a comma-separated tag list.
LLM_POOL_MODE="${LLM_POOL_MODE:-0}"
LLM_POOL_KEY_TAGS_STR="${LLM_POOL_KEY_TAGS_STR:-}"
KEY_FILE_PATH="${KEY_FILE_PATH:-}"
# POOL_CHECKPOINT stores per-case task state, so interrupted pool runs can be
# inspected/restarted without losing completed work.
POOL_CHECKPOINT="${POOL_CHECKPOINT:-}"
POOL_TASK_MAX_ATTEMPTS="${POOL_TASK_MAX_ATTEMPTS:-5}"
POOL_RETRY_COOLDOWN_INITIAL="${POOL_RETRY_COOLDOWN_INITIAL:-30}"
POOL_RETRY_COOLDOWN_MAX="${POOL_RETRY_COOLDOWN_MAX:-300}"
# POOL_REQUEST_INTERVAL: minimum seconds between requests per key/worker.
POOL_REQUEST_INTERVAL="${POOL_REQUEST_INTERVAL:-1}"
# POOL_PROGRESS_INTERVAL: seconds between progress log updates.
POOL_PROGRESS_INTERVAL="${POOL_PROGRESS_INTERVAL:-5}"
# POOL_LOG_PATH and SUMMARY_PATH are normally set by run_benchmark_v2.sh.
POOL_LOG_PATH="${POOL_LOG_PATH:-}"
SUMMARY_PATH="${SUMMARY_PATH:-}"

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# BDI_CASES_PATH: source case bank used for GT extraction.
BDI_CASES_PATH="${BDI_CASES_PATH:-${PROJECT_ROOT}/data/bdi_cases.jsonl}"
# CONFIG_LIST_PATH: model/API config list. Override for alternate providers.
CONFIG_LIST_PATH="${CONFIG_LIST_PATH:-${PROJECT_ROOT}/configs/config_list.json}"
# OUTPUT_PATH: JSONL output with one v2 GT record per case/stage.
OUTPUT_PATH="${OUTPUT_PATH:-${PROJECT_ROOT}/output/gt_cluster_bdi/gt_clusters.jsonl}"

mkdir -p "$(dirname "$OUTPUT_PATH")"
cd "$PROJECT_ROOT"

if [ "$LLM_POOL_MODE" = "1" ]; then
  key_args=()
  if [ -n "$KEY_FILE_PATH" ]; then
    key_args+=(--key-file-path "$KEY_FILE_PATH")
  elif [ -n "$LLM_POOL_KEY_TAGS_STR" ]; then
    IFS=',' read -r -a pool_tags <<< "$LLM_POOL_KEY_TAGS_STR"
    for tag in "${pool_tags[@]}"; do
      [ -n "$tag" ] && key_args+=(--key-tag "$tag")
    done
  else
    key_args+=(--key-tag "$MODEL_TAG")
  fi
  optional_args=()
  [ -n "$POOL_LOG_PATH" ] && optional_args+=(--log-path "$POOL_LOG_PATH")
  [ -n "$SUMMARY_PATH" ] && optional_args+=(--summary-path "$SUMMARY_PATH")

  python3 -m bdi_bench.gt_cluster_extract_pool \
    --bdi-cases-path "$BDI_CASES_PATH" \
    --output-path "$OUTPUT_PATH" \
    --checkpoint-path "${POOL_CHECKPOINT:-$(dirname "$OUTPUT_PATH")/gt_cluster_pool_tasks.jsonl}" \
    --config-list-path "$CONFIG_LIST_PATH" \
    "${key_args[@]}" \
    --temperature "$TEMPERATURE" \
    --max-output-tokens "$MAX_OUTPUT_TOKENS" \
    --max-output-tokens-cap "$MAX_OUTPUT_TOKENS_CAP" \
    --request-interval "$POOL_REQUEST_INTERVAL" \
    --task-max-attempts "$POOL_TASK_MAX_ATTEMPTS" \
    --retry-cooldown-initial "$POOL_RETRY_COOLDOWN_INITIAL" \
    --retry-cooldown-max "$POOL_RETRY_COOLDOWN_MAX" \
    --progress-interval "$POOL_PROGRESS_INTERVAL" \
    --case-ids-file "$CASE_IDS_FILE" \
    --stage-filter "$STAGE_FILTER" \
    --limit "$LIMIT" \
    "${optional_args[@]}"
  exit 0
fi

python3 -m bdi_bench.gt_cluster_extractor \
  --bdi_cases_path "$BDI_CASES_PATH" \
  --output_path "$OUTPUT_PATH" \
  --config_list_path "$CONFIG_LIST_PATH" \
  --model_tag "$MODEL_TAG" \
  --temperature "$TEMPERATURE" \
  --max_output_tokens "$MAX_OUTPUT_TOKENS" \
  --max_output_tokens_cap "$MAX_OUTPUT_TOKENS_CAP" \
  --request_interval_sec "$REQUEST_INTERVAL" \
  --max_retries "$MAX_RETRIES" \
  --retry_cooldown_initial_sec "$RETRY_COOLDOWN_INITIAL" \
  --retry_cooldown_max_sec "$RETRY_COOLDOWN_MAX" \
  --case_ids_file "$CASE_IDS_FILE" \
  --stage_filter "$STAGE_FILTER" \
  --limit "$LIMIT"
