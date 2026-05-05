#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Single-case pipeline: output conversation/json -> agent trace (prep-only, no scoring)
#
# Usage:
#   bash example/bdi_agent_trace_from_output_case.sh \
#     [conversation_json] [case_json] [agent_trace_output] [summary_output]
#
# Example:
#   bash example/bdi_agent_trace_from_output_case.sh \
#     output/MAC/inital/deepseek-chat/4-10/1/3560170_conversation.json \
#     output/MAC/inital/deepseek-chat/4-10/1/3560170.json
#
# Optional env:
#   WORK_DIR=/tmp/bdi_single_case_extract
#   EXTRACT_MODE=rule|llm       (default: llm)
#   VERIFY_MODE=lexical|llm     (default: llm)
#   MODEL_CONFIG=configs/bdi/model_provider.yaml
#   SUPPORT_LABELS=supported
#   REPORT_DATE=20260201

CONV_PATH="${1:-output/MAC/inital/deepseek-chat/4-10/1/3560170_conversation.json}"
CASE_PATH="${2:-output/MAC/inital/deepseek-chat/4-10/1/3560170.json}"

if [[ ! -f "${CONV_PATH}" ]]; then
  echo "[ERROR] conversation file not found: ${CONV_PATH}" >&2
  exit 1
fi
if [[ ! -f "${CASE_PATH}" ]]; then
  echo "[ERROR] case file not found: ${CASE_PATH}" >&2
  exit 1
fi

WORK_DIR="${WORK_DIR:-/tmp/bdi_single_case_extract}"
EXTRACT_MODE="${EXTRACT_MODE:-llm}"
VERIFY_MODE="${VERIFY_MODE:-llm}"
MODEL_CONFIG="${MODEL_CONFIG:-configs/bdi/model_provider.yaml}"
SUPPORT_LABELS="${SUPPORT_LABELS:-supported}"

mkdir -p "${WORK_DIR}"

# Parse stage/case_id from paths and case json
read -r CASE_ID STAGE <<<"$(python3 - "${CONV_PATH}" "${CASE_PATH}" <<'PY'
import json
import pathlib
import sys

conv = pathlib.Path(sys.argv[1])
case = pathlib.Path(sys.argv[2])

parts = [p.lower() for p in conv.parts]
stage = "inital"
for token in ("inital", "follow_up"):
    if token in parts:
        stage = token
        break

case_id = case.stem
try:
    data = json.load(open(case, "r", encoding="utf-8"))
    if data.get("Crl") is not None:
        case_id = str(data.get("Crl"))
except Exception:
    pass

print(case_id, stage)
PY
)"

AGENT_TRACE_OUT="${3:-data/bdi_agent_traces_case_${CASE_ID}.jsonl}"
DATE_TAG="${REPORT_DATE:-$(date +%Y%m%d)}"
SUMMARY_OUT="${4:-reports/bdi_agent_trace_case_${CASE_ID}_summary_${DATE_TAG}.json}"

DATASET_JSON="${WORK_DIR}/single_case_dataset_${CASE_ID}.json"
CASES_JSONL="${WORK_DIR}/single_case_bdi_cases_${CASE_ID}.jsonl"
OUTPUT_SUBSET_DIR="${WORK_DIR}/single_case_output_${CASE_ID}"
RAW_JSONL="${WORK_DIR}/single_case_raw_${CASE_ID}.jsonl"
EXTRACTED_JSONL="${WORK_DIR}/single_case_extracted_${CASE_ID}.jsonl"
VERIFIED_JSONL="${WORK_DIR}/single_case_verified_${CASE_ID}.jsonl"

# Build minimal raw dataset JSON expected by bdi_convert_cases.py
python3 - "${CASE_PATH}" "${DATASET_JSON}" <<'PY'
import json
import pathlib
import sys

case_path = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
data = json.load(open(case_path, "r", encoding="utf-8"))

case_url = str(data.get("Crl", case_path.stem))
record = {
    "Case URL": case_url,
    "Final Name": data.get("Name"),
    "Type": data.get("Type"),
    "Initial Presentation": data.get("Presentation", ""),
    "Follow-up Presentation": data.get("Presentation", ""),
}

payload = {"Cases": [record]}
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)
PY

# Convert single case into BDI case JSONL (creates both inital/follow_up stage records)
python3 bdi_convert_cases.py \
  --input "${DATASET_JSON}" \
  --output "${CASES_JSONL}" \
  --overwrite

# Build isolated input dir containing only the target conversation
TARGET_DIR="${OUTPUT_SUBSET_DIR}/MAC/${STAGE}/single-model/single-setting/1"
mkdir -p "${TARGET_DIR}"
cp "${CONV_PATH}" "${TARGET_DIR}/"

# Normalize conversation -> raw turns
python3 bdi_normalize_trace.py \
  --input_dir "${OUTPUT_SUBSET_DIR}" \
  --output "${RAW_JSONL}" \
  --overwrite

# Extract BDI fields
if [[ "${EXTRACT_MODE}" == "llm" ]]; then
  python3 bdi_extract.py \
    --mode llm \
    --model_config "${MODEL_CONFIG}" \
    --raw_traces "${RAW_JSONL}" \
    --cases "${CASES_JSONL}" \
    --output "${EXTRACTED_JSONL}" \
    --overwrite
else
  python3 bdi_extract.py \
    --mode rule \
    --raw_traces "${RAW_JSONL}" \
    --cases "${CASES_JSONL}" \
    --output "${EXTRACTED_JSONL}" \
    --overwrite
fi

# Verify grounding
if [[ "${VERIFY_MODE}" == "llm" ]]; then
  python3 bdi_ground_verify.py \
    --mode llm \
    --model_config "${MODEL_CONFIG}" \
    --extracted "${EXTRACTED_JSONL}" \
    --cases "${CASES_JSONL}" \
    --output "${VERIFIED_JSONL}" \
    --overwrite
else
  python3 bdi_ground_verify.py \
    --mode lexical \
    --extracted "${EXTRACTED_JSONL}" \
    --cases "${CASES_JSONL}" \
    --output "${VERIFIED_JSONL}" \
    --overwrite
fi

# Build agent trace sidecar (prep-only)
python3 agent_trace/bdi_build_agent_trace.py \
  --verified "${VERIFIED_JSONL}" \
  --cases "${CASES_JSONL}" \
  --output "${AGENT_TRACE_OUT}" \
  --summary "${SUMMARY_OUT}" \
  --support_labels "${SUPPORT_LABELS}" \
  --overwrite

echo "[DONE] agent trace: ${AGENT_TRACE_OUT}"
echo "[DONE] summary: ${SUMMARY_OUT}"
echo "[INFO] intermediate files kept under: ${WORK_DIR}"
