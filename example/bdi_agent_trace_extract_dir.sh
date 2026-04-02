#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Directory-level agent-trace extraction (prep-only, no scoring)
#
# Usage:
#   bash example/bdi_agent_trace_extract_dir.sh [input_dir] [output_dir]
#
# Example:
#   bash example/bdi_agent_trace_extract_dir.sh \
#     output/MAC/inital/deepseek-chat/4-10/1 \
#     reports/agent_trace_from_output_mac_initial_4-10_1_${REPORT_DATE:-YYYYMMDD}
#
# Optional env:
#   EXTRACT_MODE=rule|llm      (default: rule)
#   VERIFY_MODE=lexical|llm    (default: lexical)
#   MODEL_CONFIG=configs/bdi/model_provider.yaml   (default LLM config)
#   CONFIG_LIST=configs/config_list.json           (optional: enable tag-based llm selection)
#   MODEL_TAG=deepseek-chat                        (tag in config_list; if empty, infer from input_dir model segment)
#   SUPPORT_LABELS=supported
#   MAX_CASES=0
#   REPORT_DATE=20260201

INPUT_DIR="${1:-output/MAC/inital/deepseek-chat/4-10/1}"
DATE_TAG="${REPORT_DATE:-$(date +%Y%m%d)}"
OUTPUT_DIR="${2:-reports/agent_trace_from_output_${DATE_TAG}}"

EXTRACT_MODE="${EXTRACT_MODE:-rule}"
VERIFY_MODE="${VERIFY_MODE:-lexical}"
MODEL_CONFIG="${MODEL_CONFIG:-configs/bdi/model_provider.yaml}"
CONFIG_LIST="${CONFIG_LIST:-}"
MODEL_TAG="${MODEL_TAG:-}"
SUPPORT_LABELS="${SUPPORT_LABELS:-supported}"
MAX_CASES="${MAX_CASES:-0}"

CMD=(python3 agent_trace/bdi_agent_trace_from_output_dir.py \
  --input_dir "${INPUT_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --extract_mode "${EXTRACT_MODE}" \
  --verify_mode "${VERIFY_MODE}" \
  --model_config "${MODEL_CONFIG}" \
  --support_labels "${SUPPORT_LABELS}" \
  --max_cases "${MAX_CASES}")

if [[ ("${EXTRACT_MODE}" == "llm" || "${VERIFY_MODE}" == "llm") && -n "${CONFIG_LIST}" ]]; then
  CMD+=(--config_list "${CONFIG_LIST}")
  if [[ -n "${MODEL_TAG}" ]]; then
    CMD+=(--model_tag "${MODEL_TAG}")
  fi
fi

"${CMD[@]}"
