#!/bin/bash
# ============================================================================
# batch_eval_metrics.sh - 分批计算 20 项 BDI 指标（并行加速）
#
# 功能：
#   将指标计算分成 N 批并行运行（不需要 API key，纯计算）。
#   合并后再统一计算汇总指标（mean/std/min/max、metrics_per_case）。
#
# 前置条件：
#   output/agent_traces_llm/bdi_agent_traces_from_output.jsonl
#   output/gt_bdi/comparison.jsonl（已合并）
#
# 输出：
#   output/gt_bdi/batch_1/gt_metrics_case_batch_1.jsonl
#   output/gt_bdi/batch_2/gt_metrics_case_batch_2.jsonl
#   ...
#   合并后: output/gt_bdi/gt_metrics_case.jsonl + gt_metrics_summary.json
#
# 用法：
#   bash bdi_bench/run/batch_eval_metrics.sh          # 启动所有批次
#   bash bdi_bench/run/batch_eval_metrics.sh 1        # 只启动第 1 批
#
# 完成后合并：
#   bash bdi_bench/run/merge_results.sh metrics
#   bash bdi_bench/run/merge_results.sh metrics_summary   # 计算汇总
# ============================================================================

set -e

# ======================================================================
# ★ 配置区 ★
# ======================================================================

# 分几批并行（不需要 API key，纯计算并行，按 CPU 核心数调整）
BATCH_COUNT="${BATCH_COUNT:-3}"

# Agent traces 总 case 数
AGENT_TOTAL=298

# ======================================================================
# ★ 配置区结束 ★
# ======================================================================

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$PROJECT_ROOT"

BATCH_SIZE=$(( (AGENT_TOTAL + BATCH_COUNT - 1) / BATCH_COUNT ))

AGENT_TRACES_PATH="${PROJECT_ROOT}/output/agent_traces_llm/bdi_agent_traces_from_output.jsonl"
COMPARISON_PATH="${PROJECT_ROOT}/output/gt_bdi/comparison.jsonl"

RUN_BATCH="${1:-}"

echo "=========================================="
echo "分批计算指标（20 项）"
echo "=========================================="
echo "批次数:         $BATCH_COUNT"
echo "总 Cases:       $AGENT_TOTAL"
echo "每批 Cases:     $BATCH_SIZE"
echo "=========================================="

for i in $(seq 1 $BATCH_COUNT); do
    if [ -n "$RUN_BATCH" ] && [ "$RUN_BATCH" != "$i" ]; then
        continue
    fi

    BATCH_START=$(( (i - 1) * BATCH_SIZE ))
    if [ "$i" -eq "$BATCH_COUNT" ]; then
        THIS_BATCH_SIZE=0
    else
        THIS_BATCH_SIZE=$BATCH_SIZE
    fi

    BATCH_DIR="${PROJECT_ROOT}/output/gt_bdi/batch_${i}"
    BATCH_CASE_OUTPUT="${BATCH_DIR}/gt_metrics_case_batch_${i}.jsonl"
    BATCH_SUMMARY_OUTPUT="${BATCH_DIR}/gt_metrics_summary_batch_${i}.json"

    mkdir -p "$BATCH_DIR"

    echo ""
    echo "--- 批次 $i/$BATCH_COUNT ---"
    echo "  Batch Start:  $BATCH_START"
    echo "  Batch Size:   ${THIS_BATCH_SIZE:-全部剩余}"
    echo "  Case Output:  $BATCH_CASE_OUTPUT"

    python3 -c "
import json
import sys
sys.path.insert(0, '.')

from bdi_bench.gt_metrics import evaluate_gt_metrics

summary = evaluate_gt_metrics(
    agent_traces_path='${AGENT_TRACES_PATH}',
    comparison_path='${COMPARISON_PATH}',
    case_output_path='${BATCH_CASE_OUTPUT}',
    summary_output_path='${BATCH_SUMMARY_OUTPUT}',
    batch_start=${BATCH_START},
    batch_size=${THIS_BATCH_SIZE},
)

print(json.dumps({'cases': summary.get('totals', {}).get('cases', 0)}, indent=2))
" &

done

wait

echo ""
echo "=========================================="
echo "所有指标批次完成！"
echo ""
echo "下一步：合并 + 生成汇总"
echo "  bash bdi_bench/run/merge_results.sh metrics"
echo "=========================================="
