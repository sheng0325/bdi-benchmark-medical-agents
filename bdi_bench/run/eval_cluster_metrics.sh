#!/bin/bash
set -e

# ======================================================================
# v2 metric aggregation
# ======================================================================
# This script is deterministic: it reads comparison records, reasoning steps,
# and agent traces, then computes full BDI v2 metrics. It does not call an LLM.
# Change these paths when you want to aggregate an already-produced v2 run.
# ======================================================================

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# CLUSTER_COMPARISON_PATH: JSONL from compare_clusters.sh.
CLUSTER_COMPARISON_PATH="${CLUSTER_COMPARISON_PATH:-${PROJECT_ROOT}/output/gt_cluster_bdi/cluster_comparison.jsonl}"
# REASONING_STEPS_PATH: JSONL from extract_agent_reasoning_steps.sh.
REASONING_STEPS_PATH="${REASONING_STEPS_PATH:-${PROJECT_ROOT}/output/reasoning_steps/reasoning_steps.jsonl}"
# AGENT_TRACES_PATH: v1-style agent traces used for collaboration and
# diagnosis fields still needed by full BDI v2.
AGENT_TRACES_PATH="${AGENT_TRACES_PATH:-${PROJECT_ROOT}/output/agent_traces.jsonl}"
# CASE_OUTPUT_PATH: per-case metrics JSONL.
CASE_OUTPUT_PATH="${CASE_OUTPUT_PATH:-${PROJECT_ROOT}/output/gt_cluster_bdi/cluster_metrics_case.jsonl}"
# SUMMARY_OUTPUT_PATH: aggregate summary JSON.
SUMMARY_OUTPUT_PATH="${SUMMARY_OUTPUT_PATH:-${PROJECT_ROOT}/output/gt_cluster_bdi/cluster_metrics_summary.json}"

mkdir -p "$(dirname "$CASE_OUTPUT_PATH")"
cd "$PROJECT_ROOT"

python3 -m bdi_bench.cluster_metrics \
  --cluster_comparison_path "$CLUSTER_COMPARISON_PATH" \
  --reasoning_steps_path "$REASONING_STEPS_PATH" \
  --agent_traces_path "$AGENT_TRACES_PATH" \
  --case_output_path "$CASE_OUTPUT_PATH" \
  --summary_output_path "$SUMMARY_OUTPUT_PATH"
