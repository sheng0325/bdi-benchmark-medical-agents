#!/bin/bash
# ============================================================================
# agent_belief_param_search.sh - Agent belief 参数搜索 + LLM judge 审计入口
#
# 功能：
#   1) 从当前 gt_metrics_case.jsonl 中按 BC 分层选择 30 个 pilot case
#   2) 对 baseline / a_track / coverage_balanced / high_recall_audit 逐组重跑 Agent BDI
#   3) 对每组输出 comparison、gt_metrics、参数汇总表
#   4) 可选：用 LLM judge 抽查新增 matched beliefs 的正确性/噪声
#
# 默认不会全量跑 302 case。默认 pilot 为低/中/高 BC 各 10 个 case。
#
# 常用：
#   bash bdi_bench/run/agent_belief_param_search.sh
#
# 只 dry-run 打印命令：
#   DRY_RUN=1 bash bdi_bench/run/agent_belief_param_search.sh
#
# 开启 LLM judge 审计：
#   AUDIT_MODEL_TAG=zhongzhuan-deepseek-v3.2-001 bash bdi_bench/run/agent_belief_param_search.sh
#
# 只验证推荐主配置 a_track：
#   CONFIGS=a_track AUDIT_MODEL_TAG=zhongzhuan-deepseek-v3.2-001 bash bdi_bench/run/agent_belief_param_search.sh
# ============================================================================

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$PROJECT_ROOT"

CURRENT_METRICS="${CURRENT_METRICS:-output/gt_bdi/gt_metrics_case.jsonl}"
INPUT_DIR="${INPUT_DIR:-output/MAC/inital/deepseek-chat/4-10/1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-output/gt_bdi/param_search}"
GT_BDI_PATH="${GT_BDI_PATH:-output/gt_bdi/gt_bdi.jsonl}"
MODEL_CONFIG="${MODEL_CONFIG:-configs/bdi/model_provider.yaml}"
CONFIG_LIST_PATH="${CONFIG_LIST_PATH:-configs/config_list.json}"
MODEL_TAG="${MODEL_TAG:-zhongzhuan-deepseek-v3.2-001}"
AUDIT_MODEL_TAG="${AUDIT_MODEL_TAG:-}"
EXTRACT_MODE="${EXTRACT_MODE:-llm}"
VERIFY_MODE="${VERIFY_MODE:-lexical}"
PER_BUCKET="${PER_BUCKET:-10}"
AUDIT_SAMPLE_SIZE="${AUDIT_SAMPLE_SIZE:-30}"
SEED="${SEED:-13}"
REQUEST_INTERVAL="${REQUEST_INTERVAL:-0}"
CONFIGS="${CONFIGS:-}"
DRY_RUN="${DRY_RUN:-0}"

CMD="python -m bdi_bench.param_search"
CMD="$CMD --current_metrics $CURRENT_METRICS"
CMD="$CMD --input_dir $INPUT_DIR"
CMD="$CMD --output_root $OUTPUT_ROOT"
CMD="$CMD --gt_bdi_path $GT_BDI_PATH"
CMD="$CMD --model_config $MODEL_CONFIG"
CMD="$CMD --config_list_path $CONFIG_LIST_PATH"
CMD="$CMD --model_tag $MODEL_TAG"
CMD="$CMD --extract_mode $EXTRACT_MODE"
CMD="$CMD --verify_mode $VERIFY_MODE"
CMD="$CMD --per_bucket $PER_BUCKET"
CMD="$CMD --audit_sample_size $AUDIT_SAMPLE_SIZE"
CMD="$CMD --seed $SEED"
CMD="$CMD --request_interval_sec $REQUEST_INTERVAL"

if [ -n "$AUDIT_MODEL_TAG" ]; then
    CMD="$CMD --audit_model_tag $AUDIT_MODEL_TAG"
fi

if [ -n "$CONFIGS" ]; then
    CMD="$CMD --configs $CONFIGS"
fi

if [ "$DRY_RUN" = "1" ]; then
    CMD="$CMD --dry_run"
fi

echo "=========================================="
echo "Agent belief 参数搜索"
echo "=========================================="
echo "Current Metrics: $CURRENT_METRICS"
echo "Input Dir:       $INPUT_DIR"
echo "Output Root:     $OUTPUT_ROOT"
echo "Model Tag:       $MODEL_TAG"
echo "Audit Model Tag: ${AUDIT_MODEL_TAG:-无}"
echo "Verify Mode:     $VERIFY_MODE"
echo "Per Bucket:      $PER_BUCKET"
echo "Configs:         ${CONFIGS:-all}"
echo "Dry Run:         $DRY_RUN"
echo "=========================================="
echo "Running: $CMD"
echo ""

$CMD

echo ""
echo "Done."
echo "Summary JSON: $OUTPUT_ROOT/param_search_summary.json"
echo "Summary CSV:  $OUTPUT_ROOT/param_search_summary.csv"
