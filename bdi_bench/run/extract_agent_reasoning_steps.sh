#!/bin/bash
set -e

# ======================================================================
# v2 agent reasoning-step extraction
# ======================================================================
# This script reads agent traces produced by extract_agent_bdi.sh and uses an
# LLM to split long agent turns into reasoning_steps. It does not read raw MAC
# output directly and does not require changing the original multi-agent prompt.
# Adjustable variables can be overridden from the command line, for example:
#   AGENT_TRACES_PATH=... OUTPUT_PATH=... bash bdi_bench/run/extract_agent_reasoning_steps.sh
# ======================================================================

# MODEL_TAG: config tag from configs/config_list.json used in non-pool mode,
# and as fallback key tag in pool mode when no pool list is provided.
MODEL_TAG="${MODEL_TAG:-siliconflow-deepseek-v3.2-001}"
# TEMPERATURE=0 keeps reasoning-step extraction stable. Raising it may split
# the same long turn differently across runs.
TEMPERATURE="${TEMPERATURE:-0.0}"
# MAX_OUTPUT_TOKENS: output budget per agent trace/case. Increase if long
# multi-agent conversations are being truncated.
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-1600}"
# MAX_OUTPUT_TOKENS_CAP: adaptive retry ceiling when the API truncates JSON
# because the output hit the token limit. 0 means use the client default cap.
MAX_OUTPUT_TOKENS_CAP="${MAX_OUTPUT_TOKENS_CAP:-0}"
# REQUEST_INTERVAL / MAX_RETRIES / RETRY_COOLDOWN_* apply only to non-pool
# mode. run_benchmark_v2.sh normally uses pool mode and POOL_* values.
REQUEST_INTERVAL="${REQUEST_INTERVAL:-60}"
MAX_RETRIES="${MAX_RETRIES:-5}"
RETRY_COOLDOWN_INITIAL="${RETRY_COOLDOWN_INITIAL:-30}"
RETRY_COOLDOWN_MAX="${RETRY_COOLDOWN_MAX:-300}"
# LIMIT=0 means all traces. Set a positive number for smoke tests.
LIMIT="${LIMIT:-0}"
# LLM_POOL_MODE=1 enables request-level API-key pooling. KEY_FILE_PATH can
# provide newline-delimited key/config tags; otherwise LLM_POOL_KEY_TAGS_STR
# should be a comma-separated tag list.
LLM_POOL_MODE="${LLM_POOL_MODE:-0}"
LLM_POOL_KEY_TAGS_STR="${LLM_POOL_KEY_TAGS_STR:-}"
KEY_FILE_PATH="${KEY_FILE_PATH:-}"
# POOL_CHECKPOINT stores per-trace task state for resumability/audit.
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
# AGENT_TRACES_PATH: JSONL from the previous agent_extract stage.
AGENT_TRACES_PATH="${AGENT_TRACES_PATH:-${PROJECT_ROOT}/output/agent_traces_llm/bdi_agent_traces_from_output.jsonl}"
# CONFIG_LIST_PATH: model/API config list. Override for alternate providers.
CONFIG_LIST_PATH="${CONFIG_LIST_PATH:-${PROJECT_ROOT}/configs/config_list.json}"
# OUTPUT_PATH: JSONL output with reasoning_steps per case.
OUTPUT_PATH="${OUTPUT_PATH:-${PROJECT_ROOT}/output/reasoning_steps/reasoning_steps.jsonl}"
# GT_CLUSTER_PATH: optional v2 GT clusters used only to provide legal cluster IDs
# for handled_cluster_ids / target_cluster_ids linking during extraction.
GT_CLUSTER_PATH="${GT_CLUSTER_PATH:-}"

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

  python3 -m bdi_bench.reasoning_step_extract_pool \
    --agent-traces-path "$AGENT_TRACES_PATH" \
    --output-path "$OUTPUT_PATH" \
    --checkpoint-path "${POOL_CHECKPOINT:-$(dirname "$OUTPUT_PATH")/reasoning_step_pool_tasks.jsonl}" \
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
    --gt-cluster-path "$GT_CLUSTER_PATH" \
    --limit "$LIMIT" \
    "${optional_args[@]}"
  exit 0
fi

python3 -m bdi_bench.reasoning_step_extractor \
  --agent_traces_path "$AGENT_TRACES_PATH" \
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
  --gt_cluster_path "$GT_CLUSTER_PATH" \
  --limit "$LIMIT"
