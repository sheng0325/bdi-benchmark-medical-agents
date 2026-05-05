#!/bin/bash
# ============================================================================
# extract_agent_bdi.sh - 用 LLM 提取器从对话日志提取 Agent BDI
#
# 功能：
#   运行 5 步流水线将原始对话日志转换为结构化 Agent BDI traces：
#     1) bdi_convert_cases.py     → 病例格式转换
#     2) bdi_normalize_trace.py   → 对话规范化
#     3) bdi_extract.py           → LLM 逐 turn 提取 BDI（核心步骤）
#     4) bdi_ground_verify.py     → 证据验证
#     5) bdi_build_agent_trace.py → 组装最终 agent traces
#   支持分批运行（多 API key 并行）
#
# 输入：
#   output/MAC/inital/deepseek-chat/4-10/1/（包含 *_conversation.json 和 *.json）
#
# 输出：
#   output/agent_traces_llm/bdi_agent_traces_from_output.jsonl
#   （或 BATCH_ID 非空时 OUTPUT_ROOT/batch_{BATCH_ID}/...）
#
# 用法：
#   # 全量运行
#   bash bdi_bench/run/extract_agent_bdi.sh
#
#   # 分批运行（每个终端/进程使用不同 API key）
#   终端1: BATCH_ID=1 BATCH_START=0   MAX_CASES=149 MODEL_TAG=zhongzhuan-deepseek-v3.2-001 bash bdi_bench/run/extract_agent_bdi.sh
#   终端2: BATCH_ID=2 BATCH_START=149 MAX_CASES=0   MODEL_TAG=zhongzhuan-deepseek-v3.2-002 bash bdi_bench/run/extract_agent_bdi.sh
#
#   # 分批完成后合并
#   bash bdi_bench/run/merge_results.sh agent_bdi
#
# 可调参数（环境变量）：
#   MODEL_TAG          - LLM 配置标签（默认 zhongzhuan-deepseek-v3.2-001）
#   INPUT_DIR          - 输入目录（默认 output/MAC/inital/deepseek-chat/4-10/1）
#   OUTPUT_ROOT        - 输出根目录（默认 output/agent_traces_llm）
#   EXTRACT_MODE       - 提取模式: llm 或 rule（默认 llm）
#   TEMPERATURE        - Agent extract 的 LLM temperature（默认 0.0）
#   VERIFY_MODE        - 验证模式: lexical 或 llm（默认 lexical）
#   QUALITY_PROFILE    - 提取质量配置（默认 eval_balanced，a_track 主配置）
#   VERIFY_QUALITY_PROFILE - 验证质量配置（默认 eval_balanced，a_track 主配置）
#   MAX_BELIEFS_PER_TURN - 每轮最多保留 belief 数（默认 7，a_track 主配置）
#   BELIEF_MIN_OVERLAP - belief-evidence overlap 阈值（默认 0.38，a_track 主配置）
#   EVIDENCE_CONTEXT_TOP_K - 注入抽取 prompt 的 evidence 数（默认 12，a_track 主配置）
#   CANDIDATE_TOP_K    - LLM verify 候选 evidence 数（默认 10，a_track 主配置）
#   SUPPORT_TAU        - supported 阈值（默认 0.70）
#   PARTIAL_TAU        - partial 阈值（默认 0.40）
#   LINK_POLICY        - strict 或 trace（默认 strict，a_track 主配置）
#   SUPPORT_LABELS     - 组装 agent trace 时保留的 support labels（默认 supported）
#   REQUEST_INTERVAL   - API 请求间隔秒数（默认 60）
#   MAX_CASES          - 本批处理数量上限，0=全部（默认 0）
#   MAX_RETRIES        - API 最大重试次数（默认 5）
#   VERIFY_MAX_RETRIES - LLM verify 最大重试次数（默认同 MAX_RETRIES）
#   RETRY_COOLDOWN_INITIAL - API 失败首次冷却秒数（默认 30）
#   RETRY_COOLDOWN_MAX - API 失败最大冷却秒数（默认 300）
#   LLM_POOL_MODE     - 1=在 bdi_extract.py 内使用请求级 key 池（默认 0）
#   LLM_POOL_KEY_TAGS_STR - pool mode key tag 逗号分隔列表
#   BATCH_ID           - 批次编号，非空时输出到 OUTPUT_DIR/batch_{BATCH_ID}/（默认空）
#   BATCH_START        - 起始 case 索引，0-based（默认 0）
# ============================================================================

set -e

# ===== 可调参数 =====
MODEL_TAG="${MODEL_TAG:-zhongzhuan-deepseek-v3.2-001}"
INPUT_DIR="${INPUT_DIR:-output/MAC/inital/deepseek-chat/4-10/1}"
EXTRACT_MODE="${EXTRACT_MODE:-llm}"
TEMPERATURE="${TEMPERATURE:-0.0}"
VERIFY_MODE="${VERIFY_MODE:-lexical}"
QUALITY_PROFILE="${QUALITY_PROFILE:-eval_balanced}"
VERIFY_QUALITY_PROFILE="${VERIFY_QUALITY_PROFILE:-eval_balanced}"
MAX_BELIEFS_PER_TURN="${MAX_BELIEFS_PER_TURN:-7}"
BELIEF_MIN_OVERLAP="${BELIEF_MIN_OVERLAP:-0.38}"
EVIDENCE_CONTEXT_TOP_K="${EVIDENCE_CONTEXT_TOP_K:-12}"
CANDIDATE_TOP_K="${CANDIDATE_TOP_K:-10}"
SUPPORT_TAU="${SUPPORT_TAU:-0.70}"
PARTIAL_TAU="${PARTIAL_TAU:-0.40}"
LINK_POLICY="${LINK_POLICY:-strict}"
SUPPORT_LABELS="${SUPPORT_LABELS:-supported}"
REQUEST_INTERVAL="${REQUEST_INTERVAL:-60}"
MAX_CASES="${MAX_CASES:-0}"
MAX_RETRIES="${MAX_RETRIES:-5}"
VERIFY_MAX_RETRIES="${VERIFY_MAX_RETRIES:-$MAX_RETRIES}"
RETRY_COOLDOWN_INITIAL="${RETRY_COOLDOWN_INITIAL:-30}"
RETRY_COOLDOWN_MAX="${RETRY_COOLDOWN_MAX:-300}"
LLM_POOL_MODE="${LLM_POOL_MODE:-0}"
LLM_POOL_KEY_TAGS_STR="${LLM_POOL_KEY_TAGS_STR:-}"
LLM_POOL_KEY_FILE_PATH="${LLM_POOL_KEY_FILE_PATH:-}"
LLM_POOL_TASK_MAX_ATTEMPTS="${LLM_POOL_TASK_MAX_ATTEMPTS:-5}"
LLM_POOL_RETRY_COOLDOWN_INITIAL="${LLM_POOL_RETRY_COOLDOWN_INITIAL:-10}"
LLM_POOL_RETRY_COOLDOWN_MAX="${LLM_POOL_RETRY_COOLDOWN_MAX:-60}"
LLM_POOL_REQUEST_INTERVAL="${LLM_POOL_REQUEST_INTERVAL:-0.5}"
LLM_POOL_PROGRESS_INTERVAL="${LLM_POOL_PROGRESS_INTERVAL:-10}"
BATCH_ID="${BATCH_ID:-}"
BATCH_START="${BATCH_START:-0}"
RUN_ROOT="${RUN_ROOT:-}"
RUN_ID="${RUN_ID:-}"
STAGE_NAME="${STAGE_NAME:-agent_extract}"
SUMMARY_PATH="${SUMMARY_PATH:-}"
LOG_PATH="${LOG_PATH:-}"
STATUS_PATH="${STATUS_PATH:-}"
SPLIT_NAME="${SPLIT_NAME:-}"
CASE_IDS_FILE="${CASE_IDS_FILE:-}"

# ===== 路径配置 =====
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CONFIG_LIST_PATH="${PROJECT_ROOT}/configs/config_list.json"
if [ -n "${OUTPUT_ROOT:-}" ]; then
    OUTPUT_ROOT="${OUTPUT_ROOT}"
elif [ -n "$RUN_ROOT" ]; then
    OUTPUT_ROOT="${RUN_ROOT}/agent_extract"
else
    OUTPUT_ROOT="${PROJECT_ROOT}/output/agent_traces_llm"
fi

if [ -n "$BATCH_ID" ]; then
    OUTPUT_DIR="${OUTPUT_ROOT}/batch_${BATCH_ID}"
else
    OUTPUT_DIR="${OUTPUT_ROOT}"
fi

cd "$PROJECT_ROOT"

# ===== 生成带请求间隔的临时配置文件（防限流） =====
mkdir -p "${OUTPUT_DIR}/_work"

python3 -c "
import json

with open('${CONFIG_LIST_PATH}') as f:
    entries = json.load(f)

entry = None
for e in entries:
    if '${MODEL_TAG}' in str(e.get('tags', [])):
        entry = e
        break

if not entry:
    print('ERROR: model tag ${MODEL_TAG} not found in ${CONFIG_LIST_PATH}')
    exit(1)

cfg = {
    'provider': 'compatible',
    'model': entry['model'],
    'base_url': entry['base_url'],
    'api_key': entry['api_key'],
    'timeout': 120,
    'temperature': ${TEMPERATURE},
    'max_retries': ${MAX_RETRIES},
    'max_output_tokens': 2000,
    'request_interval_sec': ${REQUEST_INTERVAL},
    'retry_cooldown_initial_sec': ${RETRY_COOLDOWN_INITIAL},
    'retry_cooldown_max_sec': ${RETRY_COOLDOWN_MAX},
}

with open('${OUTPUT_DIR}/_work/model_config.json', 'w') as f:
    json.dump(cfg, f, indent=2)

print('Model config written: ${OUTPUT_DIR}/_work/model_config.json')
print(f\"Model: {entry['model']}\")
print(f\"Base URL: {entry['base_url']}\")
print(f\"Request interval: ${REQUEST_INTERVAL}s\")
"

# ===== 打印配置 =====
echo "=========================================="
echo "提取 Agent BDI（LLM-based）"
echo "=========================================="
echo "Model Tag:        $MODEL_TAG"
echo "Extract Mode:     $EXTRACT_MODE"
echo "Temperature:      $TEMPERATURE"
echo "Verify Mode:      $VERIFY_MODE"
echo "Quality Profile:  $QUALITY_PROFILE"
echo "Verify Profile:   $VERIFY_QUALITY_PROFILE"
echo "Max Beliefs/Turn: ${MAX_BELIEFS_PER_TURN:-profile default}"
echo "Belief Overlap:   ${BELIEF_MIN_OVERLAP:-profile default}"
echo "Evidence Top K:   ${EVIDENCE_CONTEXT_TOP_K:-profile default}"
echo "Candidate Top K:  ${CANDIDATE_TOP_K:-profile default}"
echo "Support Labels:   $SUPPORT_LABELS"
echo "Request Interval: ${REQUEST_INTERVAL}s"
echo "Max Cases:        $MAX_CASES"
echo "Max Retries:      $MAX_RETRIES"
echo "Retry Cooldown:   ${RETRY_COOLDOWN_INITIAL}s -> ${RETRY_COOLDOWN_MAX}s"
echo "LLM Pool Mode:    $LLM_POOL_MODE"
echo "LLM Pool Attempts:${LLM_POOL_TASK_MAX_ATTEMPTS}"
echo "LLM Pool Interval:${LLM_POOL_REQUEST_INTERVAL}s"
echo "Batch ID:         ${BATCH_ID:-无（全量模式）}"
echo "Batch Start:      $BATCH_START"
echo "Run Root:         ${RUN_ROOT:-无}"
echo "Run ID:           ${RUN_ID:-无}"
echo "Stage Name:       $STAGE_NAME"
echo "Split Name:       ${SPLIT_NAME:-无}"
echo "Case IDs File:    ${CASE_IDS_FILE:-无}"
echo "Input:            $INPUT_DIR"
echo "Output:           $OUTPUT_DIR"
echo "Summary Path:     ${SUMMARY_PATH:-无}"
echo "=========================================="

# ===== 构建命令 =====
CMD=(
    python
    agent_trace/bdi_agent_trace_from_output_dir.py
    --input_dir "$INPUT_DIR"
    --output_dir "$OUTPUT_DIR"
    --extract_mode "$EXTRACT_MODE"
    --verify_mode "$VERIFY_MODE"
    --model_config "$OUTPUT_DIR/_work/model_config.json"
    --config_list "$CONFIG_LIST_PATH"
    --model_tag "$MODEL_TAG"
    --quality_profile "$QUALITY_PROFILE"
    --verify_quality_profile "$VERIFY_QUALITY_PROFILE"
    --support_tau "$SUPPORT_TAU"
    --partial_tau "$PARTIAL_TAU"
    --max_retries "$MAX_RETRIES"
    --verify_max_retries "$VERIFY_MAX_RETRIES"
    --link_policy "$LINK_POLICY"
    --support_labels "$SUPPORT_LABELS"
)

if [ "$LLM_POOL_MODE" = "1" ]; then
    CMD+=(--llm_pool_mode)
    CMD+=(--pool_task_max_attempts "$LLM_POOL_TASK_MAX_ATTEMPTS")
    CMD+=(--pool_retry_cooldown_initial "$LLM_POOL_RETRY_COOLDOWN_INITIAL")
    CMD+=(--pool_retry_cooldown_max "$LLM_POOL_RETRY_COOLDOWN_MAX")
    CMD+=(--pool_request_interval "$LLM_POOL_REQUEST_INTERVAL")
    CMD+=(--pool_progress_interval "$LLM_POOL_PROGRESS_INTERVAL")
    if [ -n "$LLM_POOL_KEY_FILE_PATH" ]; then
        CMD+=(--key_file_path "$LLM_POOL_KEY_FILE_PATH")
    elif [ -n "$LLM_POOL_KEY_TAGS_STR" ]; then
        IFS=',' read -r -a _pool_key_tags <<< "$LLM_POOL_KEY_TAGS_STR"
        for tag in "${_pool_key_tags[@]}"; do
            [ -n "$tag" ] && CMD+=(--key_tag "$tag")
        done
    else
        CMD+=(--key_tag "$MODEL_TAG")
    fi
fi

if [ -n "$MAX_BELIEFS_PER_TURN" ]; then
    CMD+=(--max_beliefs_per_turn "$MAX_BELIEFS_PER_TURN")
fi

if [ -n "$BELIEF_MIN_OVERLAP" ]; then
    CMD+=(--belief_min_overlap "$BELIEF_MIN_OVERLAP")
fi

if [ -n "$EVIDENCE_CONTEXT_TOP_K" ]; then
    CMD+=(--evidence_context_top_k "$EVIDENCE_CONTEXT_TOP_K")
fi

if [ -n "$CANDIDATE_TOP_K" ]; then
    CMD+=(--candidate_top_k "$CANDIDATE_TOP_K")
fi

if [ "$MAX_CASES" -gt 0 ]; then
    CMD+=(--max_cases "$MAX_CASES")
fi

if [ "$BATCH_START" -gt 0 ]; then
    CMD+=(--batch_start "$BATCH_START")
fi

if [ -n "$CASE_IDS_FILE" ]; then
    CMD+=(--case_ids_file "$CASE_IDS_FILE")
fi

# ===== 执行 =====
printf 'Running:'
printf ' %q' "${CMD[@]}"
printf '\n\n'
"${CMD[@]}"

if [ -n "$SUMMARY_PATH" ]; then
python3 -c "
import json
from pathlib import Path

summary = {
    'run_root': '${RUN_ROOT}',
    'run_id': '${RUN_ID}',
    'stage_name': '${STAGE_NAME}',
    'split_name': '${SPLIT_NAME}',
    'case_ids_file': '${CASE_IDS_FILE}',
    'output_dir': '${OUTPUT_DIR}',
    'agent_traces_path': str(Path('${OUTPUT_DIR}') / 'bdi_agent_traces_from_output.jsonl'),
    'log_path': '${LOG_PATH}',
    'status_path': '${STATUS_PATH}',
}
agent_path = Path(summary['agent_traces_path'])
if agent_path.exists():
    summary['case_rows'] = sum(1 for _ in agent_path.open('r', encoding='utf-8'))
with open('${SUMMARY_PATH}', 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
"
fi

echo ""
echo "Done! Agent traces saved to: $OUTPUT_DIR/bdi_agent_traces_from_output.jsonl"
