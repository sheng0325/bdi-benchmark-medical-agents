#!/bin/bash
# ============================================================================
# eval_metrics.sh - 计算完整 20 项 BDI 指标
#
# 功能：
#   结合原有 16 项对话过程指标和新增 4 项 GT 对比指标，输出 per-case 级别的完整评估：
#
#   原有 16 项（对话过程结构特征）：
#     EC  - Evidence Coverage     BV  - Belief Volume       BR  - Belief Redundancy
#     DC  - Desire Count          DCR - Desire Change Rate  DS  - Desire Stability
#     DD  - Desire Diversity      GC  - Goal Coverage
#     IT  - Intention Thrashing   IP  - Intention Persistence  ID_H - Intention Distribution Entropy
#     PSE - Plan Step Efficiency
#     HC  - Handoff Count         PB  - Participation Balance  NAPP - Node Agent Path Patterns
#     SBO - Shared Belief Overlap
#
#   新增 4 项（GT 对比，证据链质量）：
#     BC    - Belief Coverage:  被正确识别的 GT belief 比例
#     BD    - Desire Coverage:  被正确识别的 GT desire 比例
#     BF    - Belief Gap:       未覆盖的 GT belief 比例 (1 - BC)
#     DC_acc - Diagnosis Correctness: 最终诊断是否正确 (0 或 1)
#
#   汇总结构：
#     metrics_overall    - 全局 mean/std/min/max
#     metrics_by_group   - 按 architecture|stage|model 分组
#     metrics_per_case   - 每个 case 的完整 20 项指标（per-case 粒度，含 gt_comparison 详情）
#
# 输入：
#   output/agent_traces_llm/bdi_agent_traces_from_output.jsonl（Agent BDI traces）
#   output/gt_bdi/comparison.jsonl（对比结果，由 compare_bdi.sh 生成）
#
# 输出：
#   output/gt_bdi/gt_metrics_case.jsonl     - per-case 指标
#   output/gt_bdi/gt_metrics_summary.json   - 汇总指标（含 metrics_per_case）
#
# 用法：
#   bash bdi_bench/run/eval_metrics.sh
#
# 可调参数（环境变量）：
#   AGENT_TRACES_PATH  - Agent traces 文件路径
#   COMPARISON_PATH    - 对比结果文件路径
#   BATCH_ID           - 批次编号，非空时输出到 output/gt_bdi/batch_{BATCH_ID}/
#   BATCH_START        - 起始 case 索引，0-based（默认 0）
#   BATCH_SIZE         - 本批 case 数量，0=从起点到末尾（默认 0）
# ============================================================================

set -e

BATCH_ID="${BATCH_ID:-}"
BATCH_START="${BATCH_START:-0}"
BATCH_SIZE="${BATCH_SIZE:-0}"
RUN_ROOT="${RUN_ROOT:-}"
RUN_ID="${RUN_ID:-}"
STAGE_NAME="${STAGE_NAME:-metrics}"
SUMMARY_PATH="${SUMMARY_PATH:-}"
LOG_PATH="${LOG_PATH:-}"
STATUS_PATH="${STATUS_PATH:-}"
SPLIT_NAME="${SPLIT_NAME:-}"
CASE_IDS_FILE="${CASE_IDS_FILE:-}"

# ===== 路径配置 =====
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
if [ -n "$RUN_ROOT" ]; then
    AGENT_TRACES_PATH="${AGENT_TRACES_PATH:-${RUN_ROOT}/agent_extract/bdi_agent_traces_from_output.jsonl}"
    COMPARISON_PATH="${COMPARISON_PATH:-${RUN_ROOT}/compare/comparison.jsonl}"
else
    AGENT_TRACES_PATH="${AGENT_TRACES_PATH:-${PROJECT_ROOT}/output/agent_traces_llm/bdi_agent_traces_from_output.jsonl}"
    COMPARISON_PATH="${COMPARISON_PATH:-${PROJECT_ROOT}/output/gt_bdi/comparison.jsonl}"
fi

if [ -n "${CASE_OUTPUT_PATH:-}" ] && [ -n "${SUMMARY_OUTPUT_PATH:-}" ]; then
    CASE_OUTPUT_PATH="${CASE_OUTPUT_PATH}"
    SUMMARY_OUTPUT_PATH="${SUMMARY_OUTPUT_PATH}"
elif [ -n "$RUN_ROOT" ]; then
    if [ -n "$BATCH_ID" ]; then
        CASE_OUTPUT_PATH="${RUN_ROOT}/metrics/gt_metrics_case_batch_${BATCH_ID}.jsonl"
        SUMMARY_OUTPUT_PATH="${RUN_ROOT}/metrics/gt_metrics_summary_batch_${BATCH_ID}.json"
    else
        CASE_OUTPUT_PATH="${RUN_ROOT}/metrics/gt_metrics_case.jsonl"
        SUMMARY_OUTPUT_PATH="${RUN_ROOT}/metrics/gt_metrics_summary.json"
    fi
elif [ -n "$BATCH_ID" ]; then
    CASE_OUTPUT_PATH="${PROJECT_ROOT}/output/gt_bdi/batch_${BATCH_ID}/gt_metrics_case_batch_${BATCH_ID}.jsonl"
    SUMMARY_OUTPUT_PATH="${PROJECT_ROOT}/output/gt_bdi/batch_${BATCH_ID}/gt_metrics_summary_batch_${BATCH_ID}.json"
else
    CASE_OUTPUT_PATH="${PROJECT_ROOT}/output/gt_bdi/gt_metrics_case.jsonl"
    SUMMARY_OUTPUT_PATH="${PROJECT_ROOT}/output/gt_bdi/gt_metrics_summary.json"
fi

# ===== 前置检查 =====
if [ ! -f "$AGENT_TRACES_PATH" ]; then
    echo "ERROR: Agent traces not found: $AGENT_TRACES_PATH"
    echo "Please run extract_agent_bdi.sh first."
    exit 1
fi

if [ ! -f "$COMPARISON_PATH" ]; then
    echo "ERROR: Comparison not found: $COMPARISON_PATH"
    echo "Please run compare_bdi.sh first."
    exit 1
fi

# ===== 创建输出目录 =====
mkdir -p "$(dirname "$CASE_OUTPUT_PATH")"

# ===== 打印配置 =====
echo "=========================================="
echo "计算 20 项 BDI 指标"
echo "=========================================="
echo "Batch ID:       ${BATCH_ID:-无（全量模式）}"
echo "Batch Start:    $BATCH_START"
echo "Batch Size:     $BATCH_SIZE"
echo "Run Root:       ${RUN_ROOT:-无}"
echo "Run ID:         ${RUN_ID:-无}"
echo "Stage Name:     $STAGE_NAME"
echo "Split Name:     ${SPLIT_NAME:-无}"
echo "Case IDs File:  ${CASE_IDS_FILE:-无}"
echo "Agent Traces:   $AGENT_TRACES_PATH"
echo "Comparison:     $COMPARISON_PATH"
echo "Case Output:    $CASE_OUTPUT_PATH"
echo "Summary Output: $SUMMARY_OUTPUT_PATH"
echo "Stage Summary:  ${SUMMARY_PATH:-无}"
echo "=========================================="

# ===== 执行计算 =====
cd "$PROJECT_ROOT"

python3 -c "
import json
import sys
sys.path.insert(0, '.')

from bdi_bench.gt_metrics import evaluate_gt_metrics
from bdi_bench.io_utils import maybe_write_json

summary = evaluate_gt_metrics(
    agent_traces_path='${AGENT_TRACES_PATH}',
    comparison_path='${COMPARISON_PATH}',
    case_output_path='${CASE_OUTPUT_PATH}',
    summary_output_path='${SUMMARY_OUTPUT_PATH}',
    batch_start=${BATCH_START},
    batch_size=${BATCH_SIZE},
)

stage_summary = {
    'run_root': '${RUN_ROOT}',
    'run_id': '${RUN_ID}',
    'stage_name': '${STAGE_NAME}',
    'split_name': '${SPLIT_NAME}',
    'case_ids_file': '${CASE_IDS_FILE}',
    'status_path': '${STATUS_PATH}',
    'log_path': '${LOG_PATH}',
    'case_output_path': '${CASE_OUTPUT_PATH}',
    'metrics_summary_path': '${SUMMARY_OUTPUT_PATH}',
    'summary': summary,
}
maybe_write_json('${SUMMARY_PATH}', stage_summary)

print(json.dumps(summary, indent=2, ensure_ascii=False))
"

echo ""
echo "Done!"
echo "Per-case metrics: $CASE_OUTPUT_PATH"
echo "Summary:          $SUMMARY_OUTPUT_PATH"
