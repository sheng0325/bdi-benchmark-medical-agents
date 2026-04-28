#!/bin/bash

set -e

# ======================================================================
# ★ 配置说明 ★
# ======================================================================
# 这个脚本主要被 run_gt_proxy.sh 调用。
#
# 你通常不直接改这里的并行数量；repeatability 的整体入口参数建议在
# run_gt_proxy.sh 顶部配置区改：
#   - GT_EXTRACT_API_KEYS
#   - REPEAT_MODEL_TAG
#   - REPEAT_REQUEST_INTERVAL
#   - REPEAT_K
#   - REPEAT_SAMPLE_SIZE
#
# 当前行为：
#   1. 优先复用当前 session 传进来的 CASE_IDS_FILE
#   2. 每个 repeat 都会先按当前 session 的 case 集切分
#   3. 再按 GT_EXTRACT_API_KEYS 传进来的 tag 数量并行提取
#   4. 每个 repeat 完成后先 merge
#   5. 全部 repeat 完成后再汇总 repeatability 指标
# ======================================================================
RUN_ROOT="${RUN_ROOT:-}"
RUN_ID="${RUN_ID:-}"
STAGE_NAME="${STAGE_NAME:-repeatability}"
SUMMARY_PATH="${SUMMARY_PATH:-}"
REPEAT_K="${REPEAT_K:-3}"
REPEAT_SAMPLE_SIZE="${REPEAT_SAMPLE_SIZE:-0}"
REPEAT_SPLIT_NAME="${REPEAT_SPLIT_NAME:-repeat}"
REPEAT_CASE_IDS_FILE="${REPEAT_CASE_IDS_FILE:-}"
CASE_IDS_FILE="${CASE_IDS_FILE:-}"
REPEAT_API_KEYS_STR="${REPEAT_API_KEYS_STR:-}"
MODEL_TAG="${MODEL_TAG:-siliconflow-deepseek-v3.2-001}"
MAX_BELIEFS="${MAX_BELIEFS:-20}"
TEMPERATURE="${TEMPERATURE:-0.0}"
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-2000}"
REQUEST_INTERVAL="${REQUEST_INTERVAL:-60}"

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SPLIT_MANIFEST_PATH="${SPLIT_MANIFEST_PATH:-${PROJECT_ROOT}/configs/bdi/benchmark_split_manifest_v1.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/gt_proxy}"
SUMMARY_PATH="${SUMMARY_PATH:-${OUTPUT_DIR}/repeatability_summary.json}"
CASE_OUTPUT_PATH="${CASE_OUTPUT_PATH:-${OUTPUT_DIR}/repeatability_case.jsonl}"
REPEAT_ROOT="${OUTPUT_DIR}/repeat_runs"
mkdir -p "$REPEAT_ROOT" "${RUN_ROOT}/manifest"

if [ -z "$REPEAT_CASE_IDS_FILE" ] && [ -n "$CASE_IDS_FILE" ]; then
    REPEAT_CASE_IDS_FILE="$CASE_IDS_FILE"
fi

if [ -z "$REPEAT_CASE_IDS_FILE" ]; then
    REPEAT_CASE_IDS_FILE="${RUN_ROOT}/manifest/${REPEAT_SPLIT_NAME}_case_ids.txt"
    python3 -m bdi_bench.run_state write-case-ids \
        --split-manifest-path "$SPLIT_MANIFEST_PATH" \
        --split-name "$REPEAT_SPLIT_NAME" \
        --output-path "$REPEAT_CASE_IDS_FILE" >/dev/null
fi

if [ "$REPEAT_SAMPLE_SIZE" -gt 0 ]; then
    FILTERED_CASE_IDS_FILE="${RUN_ROOT}/manifest/${REPEAT_SPLIT_NAME}_sampled_case_ids.txt"
    head -n "$REPEAT_SAMPLE_SIZE" "$REPEAT_CASE_IDS_FILE" > "$FILTERED_CASE_IDS_FILE"
    REPEAT_CASE_IDS_FILE="$FILTERED_CASE_IDS_FILE"
fi

echo "=========================================="
echo "重复提取 GT BDI"
echo "=========================================="
echo "Run Root:          ${RUN_ROOT:-无}"
echo "Run ID:            ${RUN_ID:-无}"
echo "Repeat K:          $REPEAT_K"
echo "Repeat Split:      $REPEAT_SPLIT_NAME"
echo "Repeat Case IDs:   $REPEAT_CASE_IDS_FILE"
echo "Current Session IDs: ${CASE_IDS_FILE:-无}"
echo "Repeat API Keys:   ${REPEAT_API_KEYS_STR:-单 worker}"
echo "Repeat Root:       $REPEAT_ROOT"
echo "Summary Output:    $SUMMARY_PATH"
echo "=========================================="

REPEAT_API_KEYS=()
if [ -n "$REPEAT_API_KEYS_STR" ]; then
    IFS=',' read -r -a REPEAT_API_KEYS <<< "$REPEAT_API_KEYS_STR"
fi
if [ "${#REPEAT_API_KEYS[@]}" -eq 0 ]; then
    REPEAT_API_KEYS=("$MODEL_TAG")
fi

TOTAL_REPEAT_CASES="$(wc -l < "$REPEAT_CASE_IDS_FILE" | tr -d ' ')"
REPEAT_PATHS=()
for i in $(seq 1 "$REPEAT_K"); do
    REPEAT_OUTPUT="${REPEAT_ROOT}/repeat_${i}/gt_bdi.jsonl"
    REPEAT_SUMMARY="${REPEAT_ROOT}/repeat_${i}/extract_summary.json"
    mkdir -p "$(dirname "$REPEAT_OUTPUT")"
    echo "--- Repeat ${i}/${REPEAT_K} ---"
    WORKER_COUNT="${#REPEAT_API_KEYS[@]}"
    if [ "$WORKER_COUNT" -le 1 ]; then
        OUTPUT_PATH="$REPEAT_OUTPUT" \
        SUMMARY_PATH="$REPEAT_SUMMARY" \
        RUN_ROOT="" \
        RUN_ID="$RUN_ID" \
        STAGE_NAME="${STAGE_NAME}_extract_${i}" \
        SPLIT_NAME="$REPEAT_SPLIT_NAME" \
        CASE_IDS_FILE="$REPEAT_CASE_IDS_FILE" \
        MODEL_TAG="${REPEAT_API_KEYS[0]}" \
        MAX_BELIEFS="$MAX_BELIEFS" \
        TEMPERATURE="$TEMPERATURE" \
        MAX_OUTPUT_TOKENS="$MAX_OUTPUT_TOKENS" \
        REQUEST_INTERVAL="$REQUEST_INTERVAL" \
        SKIP_EXISTING=0 \
        bash "${PROJECT_ROOT}/bdi_bench/run/extract_gt_bdi.sh"
    else
        BATCH_SIZE=$(( (TOTAL_REPEAT_CASES + WORKER_COUNT - 1) / WORKER_COUNT ))
        PIDS=()
        EXIT_CODES=()
        LOG_DIR="${REPEAT_ROOT}/repeat_${i}/logs"
        mkdir -p "$LOG_DIR"
        for idx in "${!REPEAT_API_KEYS[@]}"; do
            BATCH_ID=$((idx + 1))
            TAG="${REPEAT_API_KEYS[$idx]}"
            BATCH_START=$(( idx * BATCH_SIZE ))
            THIS_BATCH_SIZE="$BATCH_SIZE"
            if [ "$BATCH_ID" -eq "$WORKER_COUNT" ]; then
                THIS_BATCH_SIZE=0
            fi
            BATCH_LOG="${LOG_DIR}/batch_${BATCH_ID}.log"
            BATCH_SUMMARY="${REPEAT_ROOT}/repeat_${i}/batch_${BATCH_ID}/extract_summary.json"
            echo "repeat_${i} batch_${BATCH_ID}: tag=${TAG}, start=${BATCH_START}, size=${THIS_BATCH_SIZE:-all}"
            OUTPUT_PATH="${REPEAT_ROOT}/repeat_${i}/batch_${BATCH_ID}/gt_bdi.jsonl" \
            SUMMARY_PATH="$BATCH_SUMMARY" \
            RUN_ROOT="" \
            RUN_ID="$RUN_ID" \
            STAGE_NAME="${STAGE_NAME}_extract_${i}_batch_${BATCH_ID}" \
            SPLIT_NAME="$REPEAT_SPLIT_NAME" \
            CASE_IDS_FILE="$REPEAT_CASE_IDS_FILE" \
            MODEL_TAG="$TAG" \
            MAX_BELIEFS="$MAX_BELIEFS" \
            TEMPERATURE="$TEMPERATURE" \
            MAX_OUTPUT_TOKENS="$MAX_OUTPUT_TOKENS" \
            REQUEST_INTERVAL="$REQUEST_INTERVAL" \
            BATCH_ID="$BATCH_ID" \
            BATCH_START="$BATCH_START" \
            BATCH_SIZE="$THIS_BATCH_SIZE" \
            SKIP_EXISTING=0 \
            bash "${PROJECT_ROOT}/bdi_bench/run/extract_gt_bdi.sh" >"$BATCH_LOG" 2>&1 &
            PIDS+=("$!")
        done
        REMAINING="${#PIDS[@]}"
        while [ "$REMAINING" -gt 0 ]; do
            REMAINING=0
            for idx in "${!PIDS[@]}"; do
                if kill -0 "${PIDS[$idx]}" 2>/dev/null; then
                    REMAINING=$((REMAINING + 1))
                elif [ -z "${EXIT_CODES[$idx]:-}" ]; then
                    if wait "${PIDS[$idx]}"; then
                        EXIT_CODES[$idx]=0
                    else
                        EXIT_CODES[$idx]=$?
                    fi
                fi
            done
            [ "$REMAINING" -gt 0 ] && sleep 2
        done
        FAILED=0
        for idx in "${!EXIT_CODES[@]}"; do
            if [ "${EXIT_CODES[$idx]}" -ne 0 ]; then
                FAILED=1
            fi
        done
        if [ "$FAILED" -ne 0 ]; then
            echo "ERROR: repeat ${i} parallel extraction failed"
            exit 1
        fi
        BATCH_ROOT="${REPEAT_ROOT}/repeat_${i}" OUTPUT="$REPEAT_OUTPUT" \
            bash "${PROJECT_ROOT}/bdi_bench/run/merge_results.sh" gt_bdi >/dev/null
        python3 - <<'PY' "$REPEAT_SUMMARY" "$REPEAT_OUTPUT" "$WORKER_COUNT" "$TOTAL_REPEAT_CASES"
import json
import sys
from pathlib import Path
summary_path = Path(sys.argv[1])
merged = Path(sys.argv[2])
rows = sum(1 for _ in merged.open('r', encoding='utf-8')) if merged.exists() else 0
summary_path.parent.mkdir(parents=True, exist_ok=True)
summary_path.write_text(json.dumps({
    'mode': 'parallel',
    'worker_count': int(sys.argv[3]),
    'selected_cases': int(sys.argv[4]),
    'merged_output_path': str(merged),
    'merged_rows': rows,
}, ensure_ascii=False, indent=2), encoding='utf-8')
PY
    fi
    REPEAT_PATHS+=("$REPEAT_OUTPUT")
done

python3 -m bdi_bench.gt_repeatability \
    --repeat_paths "${REPEAT_PATHS[@]}" \
    --case_output "$CASE_OUTPUT_PATH" \
    --summary_output "$SUMMARY_PATH"
