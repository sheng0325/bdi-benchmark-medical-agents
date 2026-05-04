#!/bin/bash
set -e

# ======================================================================
# v2 semantic comparison judge
# ======================================================================
# This script compares v2 GT records with agent reasoning_steps. LLM judging is
# used for semantic cluster matching, desire matching, soft intention
# alignment, and diagnosis equivalence. Metric formulas are computed later by
# eval_cluster_metrics.sh / bdi_bench.cluster_metrics.
# ======================================================================

# MODEL_TAG: config tag from configs/config_list.json for the comparison LLM.
MODEL_TAG="${MODEL_TAG:-siliconflow-deepseek-v3.2-001}"
# TEMPERATURE=0 keeps judge output stable. Raising it can change match calls.
TEMPERATURE="${TEMPERATURE:-0.0}"
# REQUEST_INTERVAL: seconds between judge requests.
REQUEST_INTERVAL="${REQUEST_INTERVAL:-60}"
# LIMIT=0 means compare all cases. Set a positive number for smoke tests.
LIMIT="${LIMIT:-0}"
# LLM_POOL_MODE=1 enables request-level API-key pooling for semantic cluster
# comparison. KEY_FILE_PATH can provide newline-delimited config tags;
# otherwise LLM_POOL_KEY_TAGS_STR should be a comma-separated tag list.
LLM_POOL_MODE="${LLM_POOL_MODE:-0}"
LLM_POOL_KEY_TAGS_STR="${LLM_POOL_KEY_TAGS_STR:-}"
KEY_FILE_PATH="${KEY_FILE_PATH:-}"
POOL_CHECKPOINT="${POOL_CHECKPOINT:-}"
POOL_TASK_MAX_ATTEMPTS="${POOL_TASK_MAX_ATTEMPTS:-5}"
POOL_RETRY_COOLDOWN_INITIAL="${POOL_RETRY_COOLDOWN_INITIAL:-30}"
POOL_RETRY_COOLDOWN_MAX="${POOL_RETRY_COOLDOWN_MAX:-300}"
POOL_REQUEST_INTERVAL="${POOL_REQUEST_INTERVAL:-1}"
POOL_PROGRESS_INTERVAL="${POOL_PROGRESS_INTERVAL:-5}"
POOL_LOG_PATH="${POOL_LOG_PATH:-}"
SUMMARY_PATH="${SUMMARY_PATH:-}"

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# GT_CLUSTER_PATH: v2 GT JSONL from extract_gt_clusters.sh.
GT_CLUSTER_PATH="${GT_CLUSTER_PATH:-${PROJECT_ROOT}/output/gt_cluster_bdi/gt_clusters.jsonl}"
# REASONING_STEPS_PATH: v2 agent reasoning-step JSONL.
REASONING_STEPS_PATH="${REASONING_STEPS_PATH:-${PROJECT_ROOT}/output/reasoning_steps/reasoning_steps.jsonl}"
# AGENT_TRACES_PATH: v1-style agent traces, used for turn/speaker and diagnosis
# fields that remain part of full BDI v2 metrics.
AGENT_TRACES_PATH="${AGENT_TRACES_PATH:-${PROJECT_ROOT}/output/agent_traces.jsonl}"
# CONFIG_LIST_PATH: model/API config list. Override for alternate providers.
CONFIG_LIST_PATH="${CONFIG_LIST_PATH:-${PROJECT_ROOT}/configs/config_list.json}"
# OUTPUT_PATH: JSONL comparison records consumed by cluster_metrics.
OUTPUT_PATH="${OUTPUT_PATH:-${PROJECT_ROOT}/output/gt_cluster_bdi/cluster_comparison.jsonl}"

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

  python3 -m bdi_bench.cluster_compare_pool \
    --gt-cluster-path "$GT_CLUSTER_PATH" \
    --reasoning-steps-path "$REASONING_STEPS_PATH" \
    --agent-traces-path "$AGENT_TRACES_PATH" \
    --output-path "$OUTPUT_PATH" \
    --checkpoint-path "${POOL_CHECKPOINT:-$(dirname "$OUTPUT_PATH")/cluster_compare_pool_tasks.jsonl}" \
    --config-list-path "$CONFIG_LIST_PATH" \
    "${key_args[@]}" \
    --temperature "$TEMPERATURE" \
    --request-interval "$POOL_REQUEST_INTERVAL" \
    --task-max-attempts "$POOL_TASK_MAX_ATTEMPTS" \
    --retry-cooldown-initial "$POOL_RETRY_COOLDOWN_INITIAL" \
    --retry-cooldown-max "$POOL_RETRY_COOLDOWN_MAX" \
    --progress-interval "$POOL_PROGRESS_INTERVAL" \
    --limit "$LIMIT" \
    "${optional_args[@]}"
  exit 0
fi

python3 -m bdi_bench.cluster_comparator \
  --gt_cluster_path "$GT_CLUSTER_PATH" \
  --reasoning_steps_path "$REASONING_STEPS_PATH" \
  --output_path "$OUTPUT_PATH" \
  --config_list_path "$CONFIG_LIST_PATH" \
  --model_tag "$MODEL_TAG" \
  --temperature "$TEMPERATURE" \
  --request_interval_sec "$REQUEST_INTERVAL" \
  --limit "$LIMIT" \
  --agent_traces_path "$AGENT_TRACES_PATH"
