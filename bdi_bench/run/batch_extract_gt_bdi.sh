#!/bin/bash
# ============================================================================
# batch_extract_gt_bdi.sh - 分批提取 GT BDI（多 API key 并行）
#
# 功能：
#   将 604 条数据分成 N 批，每批用不同 API key 并行提取 GT BDI。
#   每个批次输出到独立目录，完成后用 merge_results.sh 合并。
#
# 前置条件：
#   在 configs/config_list.json 中添加多个 API key 条目，例如：
#     {"model": "deepseek-ai/DeepSeek-V3.2", "api_key": "sk-aaa...", "base_url": "https://api.siliconflow.cn/v1", "tags": ["siliconflow-deepseek-v3.2-001"]}
#     {"model": "deepseek-ai/DeepSeek-V3.2", "api_key": "sk-bbb...", "base_url": "https://api.siliconflow.cn/v1", "tags": ["siliconflow-deepseek-v3.2-002"]}
#     {"model": "deepseek-ai/DeepSeek-V3.2", "api_key": "sk-ccc...", "base_url": "https://api.siliconflow.cn/v1", "tags": ["siliconflow-deepseek-v3.2-00N"]}
#
# 输入：
#   data/bdi_cases.jsonl（604 条）
#
# 输出：
#   output/gt_bdi/batch_1/gt_bdi.jsonl
#   output/gt_bdi/batch_2/gt_bdi.jsonl
#   output/gt_bdi/batch_3/gt_bdi.jsonl
#
# 用法：
#   bash bdi_bench/run/batch_extract_gt_bdi.sh          # 启动所有批次
#   bash bdi_bench/run/batch_extract_gt_bdi.sh 1        # 只启动第 1 批
#   bash bdi_bench/run/batch_extract_gt_bdi.sh 2        # 只启动第 2 批
#
# 完成后合并：
#   bash bdi_bench/run/merge_results.sh gt_bdi
# ============================================================================

set -e

# ======================================================================
# ★ 配置区 - 根据你的 API key 数量修改这里 ★
# ======================================================================

# API key 配置列表（对应 configs/config_list.json 中的 tags）
# 每行格式: "tag名称"
# 有几个 API key 就写几行，脚本会自动按数量均分数据
API_KEYS=(
    zhongzhuan-deepseek-v3.2-001
    zhongzhuan-deepseek-v3.2-002
)

# GT BDI 总条数（302 cases × 2 stages = 604）
# 如果不确定，运行: wc -l data/bdi_cases.jsonl
TOTAL_LINES=604

# 以下参数通常不需要改
MAX_BELIEFS="${MAX_BELIEFS:-20}"
TEMPERATURE="${TEMPERATURE:-0.0}"
REQUEST_INTERVAL="${REQUEST_INTERVAL:-10}"

# ======================================================================
# ★ 配置区结束 ★
# ======================================================================

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$PROJECT_ROOT"

NUM_BATCHES=${#API_KEYS[@]}
BATCH_SIZE=$(( (TOTAL_LINES + NUM_BATCHES - 1) / NUM_BATCHES ))

# 如果命令行指定了批次号，只运行那一批
RUN_BATCH="${1:-}"

echo "=========================================="
echo "分批提取 GT BDI"
echo "=========================================="
echo "API Key 数量:   $NUM_BATCHES"
echo "总条数:         $TOTAL_LINES"
echo "每批条数:       $BATCH_SIZE"
echo "Max Beliefs:    $MAX_BELIEFS"
echo "Temperature:    $TEMPERATURE"
echo "Request Interval: ${REQUEST_INTERVAL}s"
echo "=========================================="

PIDS=()

for i in $(seq 1 $NUM_BATCHES); do
    if [ -n "$RUN_BATCH" ] && [ "$RUN_BATCH" != "$i" ]; then
        continue
    fi

    BATCH_START=$(( (i - 1) * BATCH_SIZE ))
    # 最后一批取剩余全部
    if [ "$i" -eq "$NUM_BATCHES" ]; then
        THIS_BATCH_SIZE=0
    else
        THIS_BATCH_SIZE=$BATCH_SIZE
    fi

    TAG="${API_KEYS[$((i-1))]}"

    echo ""
    echo "--- 批次 $i/$NUM_BATCHES ---"
    echo "  Batch ID:    $i"
    echo "  Batch Start: $BATCH_START"
    echo "  Batch Size:  ${THIS_BATCH_SIZE:-全部剩余}"
    echo "  Model Tag:   $TAG"

    if [ -n "$RUN_BATCH" ]; then
        BATCH_ID=$i \
        BATCH_START=$BATCH_START \
        BATCH_SIZE=$THIS_BATCH_SIZE \
        MODEL_TAG=$TAG \
        MAX_BELIEFS=$MAX_BELIEFS \
        TEMPERATURE=$TEMPERATURE \
        REQUEST_INTERVAL=$REQUEST_INTERVAL \
        bash bdi_bench/run/extract_gt_bdi.sh
    else
        BATCH_ID=$i \
        BATCH_START=$BATCH_START \
        BATCH_SIZE=$THIS_BATCH_SIZE \
        MODEL_TAG=$TAG \
        MAX_BELIEFS=$MAX_BELIEFS \
        TEMPERATURE=$TEMPERATURE \
        REQUEST_INTERVAL=$REQUEST_INTERVAL \
        bash bdi_bench/run/extract_gt_bdi.sh &
        PIDS+=("$!")
    fi

done

if [ -z "$RUN_BATCH" ]; then
    for pid in "${PIDS[@]}"; do
        wait "$pid"
    done
fi

echo ""
echo "=========================================="
echo "所有批次完成！"
echo ""
echo "下一步：合并批次文件"
echo "  bash bdi_bench/run/merge_results.sh gt_bdi"
echo "=========================================="
