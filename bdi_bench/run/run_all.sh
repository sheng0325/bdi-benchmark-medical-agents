#!/bin/bash
# ============================================================================
# run_all.sh - BDI Benchmark 完整流水线（一键运行）
#
# 功能：
#   按顺序执行完整 4 步流水线：
#     1) extract_gt_bdi.sh      - 提取 Ground Truth BDI
#     2) extract_agent_bdi.sh   - 用 LLM 提取 Agent BDI
#     3) compare_bdi.sh         - 3 层匹配对比 GT vs Agent
#     4) eval_metrics.sh        - 计算 20 项指标 + per-case 汇总
#
#   Step 1 和 Step 2 可以并行运行（在两个终端分别执行），
#   都完成后再执行 Step 3 和 Step 4。
#   本脚本按顺序执行，如需并行请手动分别运行。
#
# 用法：
#   bash bdi_bench/run/run_all.sh
#   MODEL_TAG=deepseek-chat bash bdi_bench/run/run_all.sh
#   LIMIT=10 bash bdi_bench/run/run_all.sh                # 测试模式
#   SKIP_EXTRACT_GT=1 bash bdi_bench/run/run_all.sh       # 跳过 GT 提取
#   SKIP_EXTRACT_AGENT=1 bash bdi_bench/run/run_all.sh    # 跳过 Agent 提取
#
# 可调参数（环境变量，会传递给子脚本）：
#   MODEL_TAG          - LLM 配置标签（默认 siliconflow-deepseek-v3.2）
#   MAX_BELIEFS        - GT beliefs 数量上限（默认 20）
#   TEMPERATURE        - LLM temperature（默认 0.0）
#   REQUEST_INTERVAL   - API 请求间隔秒数（默认 60）
#   L2_THRESHOLD       - L2 相似度阈值（默认 0.6）
#   L3_RANGE_LOW       - L3 判定区间下界（默认 0.3）
#   L3_RANGE_HIGH      - L3 判定区间上界（默认 0.7）
#   LIMIT              - 处理数量上限，0=全部（默认 0）
#   SKIP_EXTRACT_GT    - 跳过 GT BDI 提取（默认 0）
#   SKIP_EXTRACT_AGENT - 跳过 Agent BDI 提取（默认 0）
# ============================================================================

set -e

# ===== 可调参数 =====
MODEL_TAG="${MODEL_TAG:-siliconflow-deepseek-v3.2-001}"
REQUEST_INTERVAL="${REQUEST_INTERVAL:-60}"
LIMIT="${LIMIT:-0}"
SKIP_EXTRACT_GT="${SKIP_EXTRACT_GT:-0}"
SKIP_EXTRACT_AGENT="${SKIP_EXTRACT_AGENT:-0}"

# ===== 路径配置 =====
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=========================================="
echo "BDI Benchmark 完整流水线"
echo "=========================================="
echo "Model Tag:         $MODEL_TAG"
echo "Request Interval:  ${REQUEST_INTERVAL}s"
echo "Limit:             $LIMIT"
echo "Skip Extract GT:   $SKIP_EXTRACT_GT"
echo "Skip Extract Agent: $SKIP_EXTRACT_AGENT"
echo "=========================================="
echo ""

# ===== Step 1: 提取 GT BDI =====
if [ "$SKIP_EXTRACT_GT" = "1" ]; then
    echo "[SKIP] Step 1: 提取 GT BDI"
else
    echo "===== Step 1: 提取 GT BDI ====="
    LIMIT=$LIMIT MODEL_TAG=$MODEL_TAG REQUEST_INTERVAL=$REQUEST_INTERVAL bash "${SCRIPT_DIR}/extract_gt_bdi.sh"
    echo ""
fi

# ===== Step 2: 提取 Agent BDI =====
if [ "$SKIP_EXTRACT_AGENT" = "1" ]; then
    echo "[SKIP] Step 2: 提取 Agent BDI"
else
    echo "===== Step 2: 提取 Agent BDI ====="
    LIMIT=$LIMIT MODEL_TAG=$MODEL_TAG REQUEST_INTERVAL=$REQUEST_INTERVAL bash "${SCRIPT_DIR}/extract_agent_bdi.sh"
    echo ""
fi

# ===== Step 3: 对比 GT vs Agent BDI =====
echo "===== Step 3: 对比 GT vs Agent BDI ====="
LIMIT=$LIMIT MODEL_TAG=$MODEL_TAG REQUEST_INTERVAL=$REQUEST_INTERVAL bash "${SCRIPT_DIR}/compare_bdi.sh"
echo ""

# ===== Step 4: 计算 20 项指标 =====
echo "===== Step 4: 计算 20 项指标 ====="
bash "${SCRIPT_DIR}/eval_metrics.sh"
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
