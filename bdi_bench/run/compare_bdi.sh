#!/bin/bash
# ============================================================================
# compare_bdi.sh - 用 LLM semantic compare 对比 GT BDI 和 Agent BDI
#
# 功能：
#   逐 case 对比 Ground Truth BDI 和 Agent BDI，计算匹配指标：
#     - BC (Belief Coverage): 被正确识别的 GT belief 比例
#     - BD (Desire Coverage): 被正确识别的 GT desire 比例
#     - BF (Belief Gap): 未覆盖的 GT belief 比例 = 1 - BC
#     - IT_align: Intention 序列对齐度
#
#   匹配机制：
#     - belief / desire semantic match: full-volume LLM judge
#     - intention alignment: 规则序列对齐
#
# 输入：
#   output/gt_bdi/gt_bdi.jsonl（GT BDI，由 extract_gt_bdi.sh 生成）
#   output/agent_traces_llm/bdi_agent_traces_from_output.jsonl（Agent BDI，由 extract_agent_bdi.sh 生成）
#
# 输出：
#   output/gt_bdi/comparison.jsonl
#
# 用法：
#   bash bdi_bench/run/compare_bdi.sh
#   L2_THRESHOLD=0.7 bash bdi_bench/run/compare_bdi.sh
#
# 可调参数（环境变量）：
#   MODEL_TAG          - semantic compare 用的 LLM 配置标签
#   L2_THRESHOLD       - 兼容保留字段，当前 full LLM semantic compare 不再主导匹配
#   L3_RANGE_LOW       - 兼容保留字段，当前 full LLM semantic compare 不再主导匹配
#   L3_RANGE_HIGH      - 兼容保留字段，当前 full LLM semantic compare 不再主导匹配
#   TEMPERATURE        - LLM temperature（默认 0.0）
#   REQUEST_INTERVAL   - API 请求间隔秒数（默认 60）
#   GT_BDI_PATH        - GT BDI 文件路径
#   AGENT_TRACES_PATH  - Agent traces 文件路径
#   LIMIT              - 处理数量上限，0=全部（默认 0）
#   BATCH_ID           - 批次编号，非空时输出到 output/gt_bdi/batch_{BATCH_ID}/
#   BATCH_START        - 起始 case 索引，0-based（默认 0）
#   BATCH_SIZE         - 本批 case 数量，0=从起点到末尾（默认 0）
# ============================================================================

set -e

# ===== 可调参数 =====
MODEL_TAG="${MODEL_TAG:-siliconflow-deepseek-v3.2-001}"
L2_THRESHOLD="${L2_THRESHOLD:-0.6}"
L3_RANGE_LOW="${L3_RANGE_LOW:-0.3}"
L3_RANGE_HIGH="${L3_RANGE_HIGH:-0.7}"
TEMPERATURE="${TEMPERATURE:-0.0}"
REQUEST_INTERVAL="${REQUEST_INTERVAL:-60}"
LIMIT="${LIMIT:-0}"
BATCH_ID="${BATCH_ID:-}"
BATCH_START="${BATCH_START:-0}"
BATCH_SIZE="${BATCH_SIZE:-0}"
RUN_ROOT="${RUN_ROOT:-}"
RUN_ID="${RUN_ID:-}"
STAGE_NAME="${STAGE_NAME:-compare}"
SUMMARY_PATH="${SUMMARY_PATH:-}"
LOG_PATH="${LOG_PATH:-}"
STATUS_PATH="${STATUS_PATH:-}"
SPLIT_NAME="${SPLIT_NAME:-}"
CASE_IDS_FILE="${CASE_IDS_FILE:-}"

# ===== 路径配置 =====
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
if [ -n "$RUN_ROOT" ]; then
    GT_BDI_PATH="${GT_BDI_PATH:-${RUN_ROOT}/gt_extract/gt_bdi.jsonl}"
    AGENT_TRACES_PATH="${AGENT_TRACES_PATH:-${RUN_ROOT}/agent_extract/bdi_agent_traces_from_output.jsonl}"
else
    GT_BDI_PATH="${GT_BDI_PATH:-${PROJECT_ROOT}/output/gt_bdi/gt_bdi.jsonl}"
    AGENT_TRACES_PATH="${AGENT_TRACES_PATH:-${PROJECT_ROOT}/output/agent_traces_llm/bdi_agent_traces_from_output.jsonl}"
fi
if [ -n "${OUTPUT_PATH:-}" ]; then
    OUTPUT_PATH="${OUTPUT_PATH}"
elif [ -n "$RUN_ROOT" ]; then
    if [ -n "$BATCH_ID" ]; then
        OUTPUT_PATH="${RUN_ROOT}/compare/batch_${BATCH_ID}/comparison.jsonl"
    else
        OUTPUT_PATH="${RUN_ROOT}/compare/comparison.jsonl"
    fi
elif [ -n "$BATCH_ID" ]; then
    OUTPUT_PATH="${PROJECT_ROOT}/output/gt_bdi/batch_${BATCH_ID}/comparison.jsonl"
else
    OUTPUT_PATH="${PROJECT_ROOT}/output/gt_bdi/comparison.jsonl"
fi
CONFIG_LIST_PATH="${PROJECT_ROOT}/configs/config_list.json"

# ===== 前置检查 =====
if [ ! -f "$GT_BDI_PATH" ]; then
    echo "ERROR: GT BDI not found: $GT_BDI_PATH"
    echo "Please run extract_gt_bdi.sh first."
    exit 1
fi

if [ ! -f "$AGENT_TRACES_PATH" ]; then
    echo "ERROR: Agent traces not found: $AGENT_TRACES_PATH"
    echo "Please run extract_agent_bdi.sh first."
    exit 1
fi

# ===== 创建输出目录 =====
mkdir -p "$(dirname "$OUTPUT_PATH")"

# ===== 打印配置 =====
echo "=========================================="
echo "对比 GT BDI 与 Agent BDI"
echo "=========================================="
echo "Model Tag:      $MODEL_TAG"
echo "L2 Threshold:   $L2_THRESHOLD"
echo "L3 Range:       [$L3_RANGE_LOW, $L3_RANGE_HIGH)"
echo "Temperature:    $TEMPERATURE"
echo "Request Interval: ${REQUEST_INTERVAL}s"
echo "Batch ID:       ${BATCH_ID:-无（全量模式）}"
echo "Batch Start:    $BATCH_START"
echo "Batch Size:     $BATCH_SIZE"
echo "Run Root:       ${RUN_ROOT:-无}"
echo "Run ID:         ${RUN_ID:-无}"
echo "Stage Name:     $STAGE_NAME"
echo "Split Name:     ${SPLIT_NAME:-无}"
echo "Case IDs File:  ${CASE_IDS_FILE:-无}"
echo "GT BDI:         $GT_BDI_PATH"
echo "Agent Traces:   $AGENT_TRACES_PATH"
echo "Output:         $OUTPUT_PATH"
echo "Summary Path:   ${SUMMARY_PATH:-无}"
echo "=========================================="

# ===== 执行对比 =====
cd "$PROJECT_ROOT"

python3 -c "
import json
import sys
sys.path.insert(0, '.')

from bdi_bench.bdi_comparator import run_bdi_comparison
from bdi_bench.io_utils import maybe_write_json

limit_arg = ${LIMIT} if ${LIMIT} > 0 else None

summary = run_bdi_comparison(
    gt_bdi_path='${GT_BDI_PATH}',
    agent_traces_path='${AGENT_TRACES_PATH}',
    output_path='${OUTPUT_PATH}',
    config_list_path='${CONFIG_LIST_PATH}',
    model_tag='${MODEL_TAG}',
    temperature=${TEMPERATURE},
    l2_threshold=${L2_THRESHOLD},
    l3_range_low=${L3_RANGE_LOW},
    l3_range_high=${L3_RANGE_HIGH},
    request_interval_sec=${REQUEST_INTERVAL},
    limit=limit_arg,
    batch_start=${BATCH_START},
    batch_size=${BATCH_SIZE},
)

summary.update({
    'run_root': '${RUN_ROOT}',
    'run_id': '${RUN_ID}',
    'stage_name': '${STAGE_NAME}',
    'split_name': '${SPLIT_NAME}',
    'case_ids_file': '${CASE_IDS_FILE}',
    'status_path': '${STATUS_PATH}',
    'log_path': '${LOG_PATH}',
})
maybe_write_json('${SUMMARY_PATH}', summary)

print(json.dumps(summary, indent=2, ensure_ascii=False))
"

echo ""
echo "Done! Comparison saved to: $OUTPUT_PATH"
