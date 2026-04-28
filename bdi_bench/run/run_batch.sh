#!/bin/bash
# ============================================================================
# run_batch.sh - 一键分批并行运行完整流水线
#
# 功能：
#   自动按 API key 数量分批，并行运行完整 4 步流水线：
#     1) 提取 GT BDI（并行）→ 合并
#     2) 提取 Agent BDI（并行）→ 合并
#     3) 对比 BDI（并行）→ 合并
#     4) 计算指标（并行）→ 合并 + 汇总
#   合并时按 _original_index 排序，保证顺序与源文件一致。
#
# 用法：
#   bash bdi_bench/run/run_batch.sh                    # 全部 4 步
#   bash bdi_bench/run/run_batch.sh gt_bdi             # 只跑 GT BDI
#   bash bdi_bench/run/run_batch.sh agent_bdi          # 只跑 Agent BDI
#   bash bdi_bench/run/run_batch.sh compare             # 只跑对比
#   bash bdi_bench/run/run_batch.sh metrics             # 只跑指标
#   bash bdi_bench/run/run_batch.sh extract             # 跑 GT + Agent 提取
#
# 可调参数（环境变量）：
#   REQUEST_INTERVAL   - API 请求间隔秒数（默认 60）
#   L2_THRESHOLD       - L2 相似度阈值（默认 0.6）
#   L3_RANGE_LOW       - L3 区间下界（默认 0.3）
#   L3_RANGE_HIGH      - L3 区间上界（默认 0.7）
#   MAX_BELIEFS        - GT beliefs 数量上限（默认 20）
#   METRICS_BATCH_COUNT- 指标计算分批数（默认 3，纯计算不需 API key）
# ============================================================================

set -e

# ======================================================================
# ★★★ 配置区 - 你只需要改这里 ★★★
# ======================================================================

# API Key 配置列表（对应 configs/config_list.json 中的 tags）
# 有几个 API key 就写几行，脚本自动按数量均分数据
API_KEYS=(
    "siliconflow-deepseek-v3.2-001"
    "siliconflow-deepseek-v3.2-002"
)

# 数据总数
GT_TOTAL=604            # data/bdi_cases.jsonl 行数（302 cases × 2 stages）
AGENT_TOTAL=298          # *_conversation.json 文件数量

# ======================================================================
# ★★★ 配置区结束 ★★★
# ======================================================================

# 通用参数
REQUEST_INTERVAL="${REQUEST_INTERVAL:-60}"
MAX_BELIEFS="${MAX_BELIEFS:-20}"
TEMPERATURE="${TEMPERATURE:-0.0}"
L2_THRESHOLD="${L2_THRESHOLD:-0.6}"
L3_RANGE_LOW="${L3_RANGE_LOW:-0.3}"
L3_RANGE_HIGH="${L3_RANGE_HIGH:-0.7}"
METRICS_BATCH_COUNT="${METRICS_BATCH_COUNT:-3}"

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$PROJECT_ROOT"

NUM_KEYS=${#API_KEYS[@]}
GT_BATCH=$(( (GT_TOTAL + NUM_KEYS - 1) / NUM_KEYS ))
AGENT_BATCH=$(( (AGENT_TOTAL + NUM_KEYS - 1) / NUM_KEYS ))

PHASE="${1:-all}"

echo "=========================================="
echo "BDI Benchmark 分批并行流水线"
echo "=========================================="
echo "API Key 数量:     $NUM_KEYS"
echo "GT BDI:           $GT_TOTAL 条 → 每批 $GT_BATCH"
echo "Agent BDI:        $AGENT_TOTAL cases → 每批 $AGENT_BATCH"
echo "Request Interval: ${REQUEST_INTERVAL}s"
echo "运行阶段:         $PHASE"
echo "=========================================="

# ===== Helper: 合并并检查 =====
merge_and_check() {
    local type="$1"
    local label="$2"
    echo ""
    echo "--- 合并 $label ---"
    bash bdi_bench/run/merge_results.sh "$type"
    echo "$label 合并完成"
}

# ======================================================================
# 阶段 1: 提取 GT BDI
# ======================================================================
run_gt_bdi() {
    echo ""
    echo "=========================================="
    echo "阶段 1: 提取 GT BDI（$NUM_KEYS 批并行）"
    echo "=========================================="

    for i in $(seq 1 $NUM_KEYS); do
        BATCH_START=$(( (i - 1) * GT_BATCH ))
        if [ "$i" -eq "$NUM_KEYS" ]; then
            THIS_BATCH_SIZE=0
        else
            THIS_BATCH_SIZE=$GT_BATCH
        fi

        TAG="${API_KEYS[$((i-1))]}"

        echo "  启动批次 $i: start=$BATCH_START, size=${THIS_BATCH_SIZE:-全部}, tag=$TAG"

        BATCH_ID=$i \
        BATCH_START=$BATCH_START \
        BATCH_SIZE=$THIS_BATCH_SIZE \
        MODEL_TAG=$TAG \
        MAX_BELIEFS=$MAX_BELIEFS \
        TEMPERATURE=$TEMPERATURE \
        REQUEST_INTERVAL=$REQUEST_INTERVAL \
        bash bdi_bench/run/extract_gt_bdi.sh &

    done

    wait
    echo "GT BDI 所有批次完成"
    merge_and_check gt_bdi "GT BDI"
}

# ======================================================================
# 阶段 2: 提取 Agent BDI
# ======================================================================
run_agent_bdi() {
    echo ""
    echo "=========================================="
    echo "阶段 2: 提取 Agent BDI（$NUM_KEYS 批并行）"
    echo "=========================================="

    for i in $(seq 1 $NUM_KEYS); do
        BATCH_START=$(( (i - 1) * AGENT_BATCH ))
        if [ "$i" -eq "$NUM_KEYS" ]; then
            THIS_MAX_CASES=0
        else
            THIS_MAX_CASES=$AGENT_BATCH
        fi

        TAG="${API_KEYS[$((i-1))]}"

        echo "  启动批次 $i: start=$BATCH_START, cases=${THIS_MAX_CASES:-全部}, tag=$TAG"

        BATCH_ID=$i \
        BATCH_START=$BATCH_START \
        MAX_CASES=$THIS_MAX_CASES \
        MODEL_TAG=$TAG \
        REQUEST_INTERVAL=$REQUEST_INTERVAL \
        bash bdi_bench/run/extract_agent_bdi.sh &

    done

    wait
    echo "Agent BDI 所有批次完成"
    merge_and_check agent_bdi "Agent BDI"
}

# ======================================================================
# 阶段 3: 对比 BDI
# ======================================================================
run_compare() {
    echo ""
    echo "=========================================="
    echo "阶段 3: 对比 GT vs Agent BDI（$NUM_KEYS 批并行）"
    echo "=========================================="

    for i in $(seq 1 $NUM_KEYS); do
        BATCH_START=$(( (i - 1) * AGENT_BATCH ))
        if [ "$i" -eq "$NUM_KEYS" ]; then
            THIS_BATCH_SIZE=0
        else
            THIS_BATCH_SIZE=$AGENT_BATCH
        fi

        TAG="${API_KEYS[$((i-1))]}"

        echo "  启动批次 $i: start=$BATCH_START, size=${THIS_BATCH_SIZE:-全部}, tag=$TAG"

        BATCH_ID=$i \
        BATCH_START=$BATCH_START \
        BATCH_SIZE=$THIS_BATCH_SIZE \
        MODEL_TAG=$TAG \
        L2_THRESHOLD=$L2_THRESHOLD \
        L3_RANGE_LOW=$L3_RANGE_LOW \
        L3_RANGE_HIGH=$L3_RANGE_HIGH \
        TEMPERATURE=$TEMPERATURE \
        REQUEST_INTERVAL=$REQUEST_INTERVAL \
        bash bdi_bench/run/compare_bdi.sh &

    done

    wait
    echo "对比所有批次完成"
    merge_and_check comparison "对比结果"
}

# ======================================================================
# 阶段 4: 计算指标
# ======================================================================
run_metrics() {
    echo ""
    echo "=========================================="
    echo "阶段 4: 计算 20 项指标（$METRICS_BATCH_COUNT 批并行）"
    echo "=========================================="

    METRICS_BATCH=$(( (AGENT_TOTAL + METRICS_BATCH_COUNT - 1) / METRICS_BATCH_COUNT ))

    for i in $(seq 1 $METRICS_BATCH_COUNT); do
        BATCH_START=$(( (i - 1) * METRICS_BATCH ))
        if [ "$i" -eq "$METRICS_BATCH_COUNT" ]; then
            THIS_BATCH_SIZE=0
        else
            THIS_BATCH_SIZE=$METRICS_BATCH
        fi

        BATCH_DIR="${PROJECT_ROOT}/output/gt_bdi/batch_${i}"
        BATCH_CASE_OUTPUT="${BATCH_DIR}/gt_metrics_case_batch_${i}.jsonl"
        BATCH_SUMMARY_OUTPUT="${BATCH_DIR}/gt_metrics_summary_batch_${i}.json"

        mkdir -p "$BATCH_DIR"

        echo "  启动批次 $i: start=$BATCH_START, size=${THIS_BATCH_SIZE:-全部}"

        python3 -c "
import json, sys
sys.path.insert(0, '.')
from bdi_bench.gt_metrics import evaluate_gt_metrics
summary = evaluate_gt_metrics(
    agent_traces_path='${PROJECT_ROOT}/output/agent_traces_llm/bdi_agent_traces_from_output.jsonl',
    comparison_path='${PROJECT_ROOT}/output/gt_bdi/comparison.jsonl',
    case_output_path='${BATCH_CASE_OUTPUT}',
    summary_output_path='${BATCH_SUMMARY_OUTPUT}',
    batch_start=${BATCH_START},
    batch_size=${THIS_BATCH_SIZE},
)
print(f'  批次 $i: {summary.get(\"totals\", {}).get(\"cases\", 0)} cases')
" &

    done

    wait
    echo "指标所有批次完成"
    merge_and_check metrics "指标"
    merge_and_check metrics_summary "指标汇总"
}

# ======================================================================
# 按阶段运行
# ======================================================================

case "$PHASE" in
    all)
        run_gt_bdi
        run_agent_bdi
        run_compare
        run_metrics
        ;;
    gt_bdi)
        run_gt_bdi
        ;;
    agent_bdi)
        run_agent_bdi
        ;;
    extract)
        run_gt_bdi
        run_agent_bdi
        ;;
    compare)
        run_compare
        ;;
    metrics)
        run_metrics
        ;;
    *)
        echo "未知阶段: $PHASE"
        echo "支持: all | gt_bdi | agent_bdi | extract | compare | metrics"
        exit 1
        ;;
esac

echo ""
echo "=========================================="
echo "全部完成！"
echo "=========================================="
echo "输出文件："
echo "  GT BDI:        output/gt_bdi/gt_bdi.jsonl"
echo "  Agent BDI:     output/agent_traces_llm/bdi_agent_traces_from_output.jsonl"
echo "  对比结果:       output/gt_bdi/comparison.jsonl"
echo "  Per-case 指标: output/gt_bdi/gt_metrics_case.jsonl"
echo "  汇总指标:       output/gt_bdi/gt_metrics_summary.json"
echo "=========================================="
