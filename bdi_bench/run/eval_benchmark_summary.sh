#!/bin/bash

set -e

RUN_ROOT="${RUN_ROOT:-}"
RUN_ID="${RUN_ID:-}"
STAGE_NAME="${STAGE_NAME:-benchmark_summary}"
SUMMARY_PATH="${SUMMARY_PATH:-}"
LOG_PATH="${LOG_PATH:-}"
STATUS_PATH="${STATUS_PATH:-}"
SPLIT_NAME="${SPLIT_NAME:-}"
CASE_IDS_FILE="${CASE_IDS_FILE:-}"
BASELINE_RUN_ID="${BASELINE_RUN_ID:-}"
BASELINE_RUN_ROOT="${BASELINE_RUN_ROOT:-}"
ENABLE_GUARDRAIL_AUDIT="${ENABLE_GUARDRAIL_AUDIT:-1}"
AUDIT_MODEL_TAG="${AUDIT_MODEL_TAG:-}"
AUDIT_SAMPLE_SIZE="${AUDIT_SAMPLE_SIZE:-40}"
AUDIT_REQUEST_INTERVAL="${AUDIT_REQUEST_INTERVAL:-0}"
AUDIT_SEED="${AUDIT_SEED:-13}"

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RUN_ROOT="${RUN_ROOT:-${PROJECT_ROOT}}"
if [ -z "$BASELINE_RUN_ROOT" ] && [ -n "$BASELINE_RUN_ID" ]; then
    BASELINE_RUN_ROOT="${PROJECT_ROOT}/output/runs/$(printf "%03d" "$BASELINE_RUN_ID")"
fi

OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/benchmark_summary}"
SUMMARY_OUTPUT_PATH="${SUMMARY_OUTPUT_PATH:-${OUTPUT_DIR}/benchmark_summary.json}"
GUARDRAIL_AUDIT_SUMMARY_PATH="${GUARDRAIL_AUDIT_SUMMARY_PATH:-${OUTPUT_DIR}/guardrail_audit_summary.json}"
CONFIG_LIST_PATH="${CONFIG_LIST_PATH:-${PROJECT_ROOT}/configs/config_list.json}"

mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "统一 Benchmark Summary"
echo "=========================================="
echo "Run Root:              $RUN_ROOT"
echo "Run ID:                ${RUN_ID:-无}"
echo "Stage Name:            $STAGE_NAME"
echo "Split Name:            ${SPLIT_NAME:-无}"
echo "Baseline Run Root:     ${BASELINE_RUN_ROOT:-无}"
echo "Enable Guardrail Audit:${ENABLE_GUARDRAIL_AUDIT}"
echo "Audit Model Tag:       ${AUDIT_MODEL_TAG:-无}"
echo "Audit Sample Size:     $AUDIT_SAMPLE_SIZE"
echo "Audit Interval:        ${AUDIT_REQUEST_INTERVAL}s"
echo "Summary Output:        $SUMMARY_OUTPUT_PATH"
echo "Stage Summary:         ${SUMMARY_PATH:-无}"
echo "=========================================="

if [ "$ENABLE_GUARDRAIL_AUDIT" = "1" ] && [ -n "$BASELINE_RUN_ROOT" ] && [ -n "$AUDIT_MODEL_TAG" ]; then
python3 - <<'PY' "$RUN_ROOT" "$BASELINE_RUN_ROOT" "$CONFIG_LIST_PATH" "$AUDIT_MODEL_TAG" "$AUDIT_SAMPLE_SIZE" "$AUDIT_SEED" "$AUDIT_REQUEST_INTERVAL" "$GUARDRAIL_AUDIT_SUMMARY_PATH"
import json
import sys
from pathlib import Path

from bdi_bench.io_utils import iter_jsonl, write_json
from bdi_bench.param_search import audit_comparisons_with_llm, summarize_audit_rows

run_root = Path(sys.argv[1])
baseline_root = Path(sys.argv[2])
comparison_rows = list(iter_jsonl(str(run_root / "compare" / "comparison.jsonl")))
baseline_rows = list(iter_jsonl(str(baseline_root / "compare" / "comparison.jsonl")))
audit_rows = audit_comparisons_with_llm(
    comparison_rows=comparison_rows,
    baseline_rows=baseline_rows,
    config_list_path=sys.argv[3],
    model_tag=sys.argv[4],
    sample_size=int(sys.argv[5]),
    seed=int(sys.argv[6]),
    request_interval_sec=float(sys.argv[7]),
)
summary = summarize_audit_rows(audit_rows)
write_json(str(Path(sys.argv[8])), summary)
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
fi

python3 -m bdi_bench.benchmark_summary \
    --run_root "$RUN_ROOT" \
    --summary_output "$SUMMARY_OUTPUT_PATH" \
    ${BASELINE_RUN_ROOT:+--baseline_run_root "$BASELINE_RUN_ROOT"} \
    --guardrail_audit_summary "$GUARDRAIL_AUDIT_SUMMARY_PATH"

python3 - <<'PY' "$SUMMARY_PATH" "$SUMMARY_OUTPUT_PATH" "$RUN_ROOT" "$RUN_ID" "$STAGE_NAME" "$SPLIT_NAME" "$CASE_IDS_FILE" "$STATUS_PATH" "$LOG_PATH"
import json
import sys
from pathlib import Path

summary_path = Path(sys.argv[1])
benchmark_summary = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
payload = {
    "run_root": sys.argv[3],
    "run_id": sys.argv[4],
    "stage_name": sys.argv[5],
    "split_name": sys.argv[6],
    "case_ids_file": sys.argv[7],
    "status_path": sys.argv[8],
    "log_path": sys.argv[9],
    "benchmark_summary": benchmark_summary,
}
summary_path.parent.mkdir(parents=True, exist_ok=True)
summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2))
PY
