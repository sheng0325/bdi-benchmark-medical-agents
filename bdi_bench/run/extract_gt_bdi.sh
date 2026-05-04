#!/bin/bash
# ============================================================================
# extract_gt_bdi.sh - 从 bdi_cases.jsonl 提取 Ground Truth BDI
#
# 功能：
#   用 LLM 从每个病例的完整描述中提取正确诊断应有的 BDI 结构：
#   - gt_beliefs: 正确诊断应有的临床发现
#   - gt_desires: 诊断团队应追求的目标
#   - gt_intentions: 推理流程应有的意图序列
#   支持断点续传（自动跳过已提取的 case）和分批运行（多 API key 并行）
#
# 输入：
#   data/bdi_cases.jsonl（302 cases × 2 stages = 604 条）
#
# 输出：
#   output/gt_bdi/gt_bdi.jsonl（或 BATCH_ID 非空时 output/gt_bdi/batch_{BATCH_ID}/gt_bdi.jsonl）
#
# 用法：
#   # 全量运行
#   bash bdi_bench/run/extract_gt_bdi.sh
#
#   # 分批运行（3 个 API key 并行，3 个终端各跑一批）
#   终端1: BATCH_ID=1 BATCH_START=0   BATCH_SIZE=202 bash bdi_bench/run/extract_gt_bdi.sh
#   终端2: BATCH_ID=2 BATCH_START=202 BATCH_SIZE=202 bash bdi_bench/run/extract_gt_bdi.sh
#   终端3: BATCH_ID=3 BATCH_START=404 BATCH_SIZE=200 bash bdi_bench/run/extract_gt_bdi.sh
#
#   # 分批完成后合并
#   bash bdi_bench/run/merge_results.sh gt_bdi
#
# 可调参数（环境变量）：
#   MODEL_TAG          - LLM 配置标签（默认 siliconflow-deepseek-v3.2-001）
#   MAX_BELIEFS        - GT beliefs 数量上限（默认 30）
#   TEMPERATURE        - LLM temperature（默认 0.0）
#   MAX_OUTPUT_TOKENS  - LLM 最大输出 token 数（默认 2000）
#   REQUEST_INTERVAL   - API 请求间隔秒数（默认 60）
#   MAX_RETRIES        - API 最大重试次数（默认 5）
#   RETRY_COOLDOWN_INITIAL - API 失败首次冷却秒数（默认 30）
#   RETRY_COOLDOWN_MAX - API 失败最大冷却秒数（默认 300）
#   SKIP_EXISTING      - 是否跳过已提取的 case，1=跳过 0=覆盖（默认 1）
#   LIMIT              - 处理数量上限，0=全部（默认 0）
#   BATCH_ID           - 批次编号，非空时输出到 output/gt_bdi/batch_{BATCH_ID}/（默认空）
#   BATCH_START        - 起始行索引，0-based（默认 0）
#   BATCH_SIZE         - 本批处理条数，0=从 BATCH_START 到末尾（默认 0）
# ============================================================================

set -e

# ===== 可调参数 =====
MODEL_TAG="${MODEL_TAG:-siliconflow-deepseek-v3.2-001}"
MAX_BELIEFS="${MAX_BELIEFS:-30}"
TEMPERATURE="${TEMPERATURE:-0.0}"
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-2000}"
REQUEST_INTERVAL="${REQUEST_INTERVAL:-60}"
MAX_RETRIES="${MAX_RETRIES:-5}"
RETRY_COOLDOWN_INITIAL="${RETRY_COOLDOWN_INITIAL:-30}"
RETRY_COOLDOWN_MAX="${RETRY_COOLDOWN_MAX:-300}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
LIMIT="${LIMIT:-0}"
BATCH_ID="${BATCH_ID:-}"
BATCH_START="${BATCH_START:-0}"
BATCH_SIZE="${BATCH_SIZE:-0}"
RUN_ROOT="${RUN_ROOT:-}"
RUN_ID="${RUN_ID:-}"
STAGE_NAME="${STAGE_NAME:-gt_extract}"
SUMMARY_PATH="${SUMMARY_PATH:-}"
LOG_PATH="${LOG_PATH:-}"
STATUS_PATH="${STATUS_PATH:-}"
SPLIT_NAME="${SPLIT_NAME:-}"
CASE_IDS_FILE="${CASE_IDS_FILE:-}"

# ===== 路径配置 =====
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BDI_CASES_PATH="${PROJECT_ROOT}/data/bdi_cases.jsonl"
CONFIG_LIST_PATH="${PROJECT_ROOT}/configs/config_list.json"

if [ -n "${OUTPUT_PATH:-}" ]; then
    OUTPUT_PATH="${OUTPUT_PATH}"
elif [ -n "$RUN_ROOT" ]; then
    if [ -n "$BATCH_ID" ]; then
        OUTPUT_PATH="${RUN_ROOT}/gt_extract/batch_${BATCH_ID}/gt_bdi.jsonl"
    else
        OUTPUT_PATH="${RUN_ROOT}/gt_extract/gt_bdi.jsonl"
    fi
elif [ -n "$BATCH_ID" ]; then
    OUTPUT_PATH="${PROJECT_ROOT}/output/gt_bdi/batch_${BATCH_ID}/gt_bdi.jsonl"
else
    OUTPUT_PATH="${PROJECT_ROOT}/output/gt_bdi/gt_bdi.jsonl"
fi

# ===== 创建输出目录 =====
mkdir -p "$(dirname "$OUTPUT_PATH")"

# ===== 打印配置 =====
echo "=========================================="
echo "提取 Ground Truth BDI"
echo "=========================================="
echo "Model Tag:      $MODEL_TAG"
echo "Max Beliefs:    $MAX_BELIEFS"
echo "Temperature:    $TEMPERATURE"
echo "Request Interval: ${REQUEST_INTERVAL}s"
echo "Max Retries:    $MAX_RETRIES"
echo "Retry Cooldown: ${RETRY_COOLDOWN_INITIAL}s -> ${RETRY_COOLDOWN_MAX}s"
echo "Skip Existing:  $SKIP_EXISTING"
echo "Limit:          $LIMIT"
echo "Batch ID:       ${BATCH_ID:-无（全量模式）}"
echo "Batch Start:    $BATCH_START"
echo "Batch Size:     $BATCH_SIZE"
echo "Run Root:       ${RUN_ROOT:-无}"
echo "Run ID:         ${RUN_ID:-无}"
echo "Stage Name:     $STAGE_NAME"
echo "Split Name:     ${SPLIT_NAME:-无}"
echo "Case IDs File:  ${CASE_IDS_FILE:-无}"
echo "Input:          $BDI_CASES_PATH"
echo "Output:         $OUTPUT_PATH"
echo "Summary Path:   ${SUMMARY_PATH:-无}"
echo "=========================================="

# ===== 执行提取 =====
cd "$PROJECT_ROOT"

python3 -c "
import json
import sys
sys.path.insert(0, '.')

from bdi_bench.gt_bdi_extractor import extract_gt_bdi_from_cases
from bdi_bench.io_utils import maybe_write_json

case_ids = None
if '${CASE_IDS_FILE}':
    with open('${CASE_IDS_FILE}', 'r', encoding='utf-8') as f:
        case_ids = [line.strip() for line in f if line.strip()]

summary = extract_gt_bdi_from_cases(
    bdi_cases_path='${BDI_CASES_PATH}',
    output_path='${OUTPUT_PATH}',
    config_list_path='${CONFIG_LIST_PATH}',
    model_tag='${MODEL_TAG}',
    max_beliefs=${MAX_BELIEFS},
    temperature=${TEMPERATURE},
    max_output_tokens=${MAX_OUTPUT_TOKENS},
    request_interval_sec=${REQUEST_INTERVAL},
    max_retries=${MAX_RETRIES},
    retry_cooldown_initial_sec=${RETRY_COOLDOWN_INITIAL},
    retry_cooldown_max_sec=${RETRY_COOLDOWN_MAX},
    skip_existing=${SKIP_EXISTING},
    limit=${LIMIT} if ${LIMIT} > 0 else None,
    batch_start=${BATCH_START},
    batch_size=${BATCH_SIZE},
    case_ids=case_ids,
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
echo "Done! GT BDI saved to: $OUTPUT_PATH"
