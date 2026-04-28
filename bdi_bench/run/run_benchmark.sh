#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

# ======================================================================
# ★ 配置区 - 日常只改这里 ★
# ======================================================================
#
# 这是完整外循环入口：
#   gt_extract -> agent_extract -> agent_proxy -> compare -> metrics -> benchmark_summary
#
# 你调参时建议按这个顺序看：
#   1) SPLIT_NAME / session 并行 key
#   2) GT extract / agent extract
#   3) agent semantic judge / compare
#   4) baseline / significance / anti-gaming
# ======================================================================
RUN_MODE="full"
# SPLIT_NAME:
# - confirmatory: 默认更大规模/正式验证
# - pilot / dev: 适合先做小规模实验
# - 这里同步你当前 GT/Agent 内循环的默认值为 pilot。
# - 如果你要正式全量实验，执行前请手动改回 confirmatory。
SPLIT_NAME="${SPLIT_NAME:-pilot}"
# MONITOR_INTERVAL:
# - 终端面板刷新间隔，单位秒
# - 同步 run_gt_proxy.sh / run_agent_proxy.sh 当前默认值
MONITOR_INTERVAL="${MONITOR_INTERVAL:-10}"

# SESSION_API_KEYS:
# - 当前 session 共用的一组 key
# - GT extract / agent extract / compare 默认都复用这组 key
# - 你日常只改这一组即可
SESSION_API_KEYS=(
    "zhongzhuan-deepseek-v3.2-006"
    "zhongzhuan-deepseek-v3.2-007"
    "zhongzhuan-deepseek-v3.2-008"
    "zhongzhuan-deepseek-v3.2-009"
    "zhongzhuan-deepseek-v3.2-010"
    "zhongzhuan-deepseek-v3.2-011"
    "zhongzhuan-deepseek-v3.2-012"
    "zhongzhuan-deepseek-v3.2-013"
    "zhongzhuan-deepseek-v3.2-014"
    "zhongzhuan-deepseek-v3.2-015"
    "zhongzhuan-deepseek-v3.2-016"
    "zhongzhuan-deepseek-v3.2-017"
    "zhongzhuan-deepseek-v3.2-018"
    "zhongzhuan-deepseek-v3.2-019"
    "zhongzhuan-deepseek-v3.2-020"
    "zhongzhuan-deepseek-v3.2-021"
    "zhongzhuan-deepseek-v3.2-022"
    "zhongzhuan-deepseek-v3.2-023"
    "zhongzhuan-deepseek-v3.2-024"
    "zhongzhuan-deepseek-v3.2-025"
    "zhongzhuan-deepseek-v3.2-026"
    "zhongzhuan-deepseek-v3.2-027"
    "zhongzhuan-deepseek-v3.2-028"
    "zhongzhuan-deepseek-v3.2-029"
    "zhongzhuan-deepseek-v3.2-030"
)
GT_EXTRACT_API_KEYS=("${SESSION_API_KEYS[@]}")
AGENT_EXTRACT_API_KEYS=("${SESSION_API_KEYS[@]}")
COMPARE_API_KEYS=("${SESSION_API_KEYS[@]}")

# ======================================================================
# GT extract 参数
# ======================================================================

# GT_MAX_BELIEFS:
# - GT 每个 case 最多保留多少条 belief
# - 同步 run_gt_proxy.sh 当前默认值
GT_MAX_BELIEFS="${GT_MAX_BELIEFS:-30}"
# GT_TEMPERATURE:
# - GT 提取温度，通常越低越稳定
# - 同步 run_gt_proxy.sh 当前默认值
GT_TEMPERATURE="${GT_TEMPERATURE:-0.1}"
# GT_EXTRACT_REQUEST_INTERVAL:
# - GT extract 每个 worker 自己的 API 间隔，单位秒
# - 同步 run_gt_proxy.sh 当前默认值
GT_EXTRACT_REQUEST_INTERVAL="${GT_EXTRACT_REQUEST_INTERVAL:-1}"

# ======================================================================
# Agent extract 参数
# 和 run_agent_proxy.sh 里含义一致
# ======================================================================

# AGENT_INPUT_DIR:
# - 原始对话输入目录
AGENT_INPUT_DIR="${AGENT_INPUT_DIR:-output/MAC/inital/deepseek-chat/4-10/1}"
# AGENT_EXTRACT_MODE:
# - llm / rule
AGENT_EXTRACT_MODE="${AGENT_EXTRACT_MODE:-llm}"
# AGENT_EXTRACT_TEMPERATURE:
# - agent_extract 自己的 LLM temperature
# - 只影响“Agent BDI 抽取”
# - 不影响后面的 semantic judge
# - 一般建议从 0.0 / 0.1 / 0.2 这几档试
AGENT_EXTRACT_TEMPERATURE="${AGENT_EXTRACT_TEMPERATURE:-0.0}"
# AGENT_VERIFY_MODE:
# - lexical / llm
AGENT_VERIFY_MODE="${AGENT_VERIFY_MODE:-lexical}"
# AGENT_QUALITY_PROFILE:
# - 抽取 profile
AGENT_QUALITY_PROFILE="${AGENT_QUALITY_PROFILE:-eval_balanced}"
# AGENT_VERIFY_QUALITY_PROFILE:
# - verify profile
AGENT_VERIFY_QUALITY_PROFILE="${AGENT_VERIFY_QUALITY_PROFILE:-eval_balanced}"
# AGENT_MAX_BELIEFS_PER_TURN:
# - 每个 turn 最多保留多少条 belief
# - 同步 run_agent_proxy.sh 当前默认值
AGENT_MAX_BELIEFS_PER_TURN="${AGENT_MAX_BELIEFS_PER_TURN:-9}"
# AGENT_BELIEF_MIN_OVERLAP:
# - belief/evidence overlap 最低阈值
AGENT_BELIEF_MIN_OVERLAP="${AGENT_BELIEF_MIN_OVERLAP:-0.38}"
# AGENT_EVIDENCE_CONTEXT_TOP_K:
# - 抽取 prompt 注入多少条 evidence
AGENT_EVIDENCE_CONTEXT_TOP_K="${AGENT_EVIDENCE_CONTEXT_TOP_K:-12}"
# AGENT_CANDIDATE_TOP_K:
# - verify 阶段候选 evidence 数量
AGENT_CANDIDATE_TOP_K="${AGENT_CANDIDATE_TOP_K:-10}"
# AGENT_SUPPORT_TAU:
# - supported 阈值
AGENT_SUPPORT_TAU="${AGENT_SUPPORT_TAU:-0.70}"
# AGENT_PARTIAL_TAU:
# - partial 阈值
AGENT_PARTIAL_TAU="${AGENT_PARTIAL_TAU:-0.40}"
# AGENT_LINK_POLICY:
# - strict / trace
AGENT_LINK_POLICY="${AGENT_LINK_POLICY:-strict}"
# AGENT_SUPPORT_LABELS:
# - 最终保留哪些 support label
AGENT_SUPPORT_LABELS="${AGENT_SUPPORT_LABELS:-supported}"
# AGENT_REQUEST_INTERVAL:
# - agent_extract 每个 worker 自己的 API 间隔，单位秒
# - 同步 run_agent_proxy.sh 当前默认值
AGENT_REQUEST_INTERVAL="${AGENT_REQUEST_INTERVAL:-1}"
# AGENT_MAX_RETRIES:
# - agent_extract 最大重试次数
AGENT_MAX_RETRIES="${AGENT_MAX_RETRIES:-5}"

# ======================================================================
# Agent proxy / semantic judge 参数
# ======================================================================

# ENABLE_AGENT_PROXY:
# - 1 = 在完整 benchmark 中启用 agent_proxy
# - 0 = 跳过 agent_proxy
ENABLE_AGENT_PROXY="${ENABLE_AGENT_PROXY:-1}"
# ENABLE_AGENT_SEMANTIC_JUDGE:
# - 1 = 开启全量 LLM semantic judge
# - 0 = 只走 rule_only fallback
ENABLE_AGENT_SEMANTIC_JUDGE="${ENABLE_AGENT_SEMANTIC_JUDGE:-1}"
# AGENT_JUDGE_API_KEYS:
# - agent semantic judge 的并行 worker 列表
# - 默认使用你提供的 judge-deepseek-001 到 010
# - 如果你删成空数组，代码会复用 AGENT_EXTRACT_API_KEYS
AGENT_JUDGE_API_KEYS=(
    "judge-deepseek-001"
    "judge-deepseek-002"
    "judge-deepseek-003"
    "judge-deepseek-004"
    "judge-deepseek-005"
    "judge-deepseek-006"
    "judge-deepseek-007"
    "judge-deepseek-008"
    "judge-deepseek-009"
    "judge-deepseek-010"
)
# AGENT_PROXY_HARD_FAIL_POLICY:
# - agent_proxy hard fail 后怎么处理
AGENT_PROXY_HARD_FAIL_POLICY="${AGENT_PROXY_HARD_FAIL_POLICY:-zero_score}"
# AGENT_PROXY_MAX_BELIEFS_PER_CASE:
# - 单个 case 在 agent_proxy 中允许的 belief 上限
AGENT_PROXY_MAX_BELIEFS_PER_CASE="${AGENT_PROXY_MAX_BELIEFS_PER_CASE:-30}"
# AGENT_JUDGE_MODEL_TAG:
# - judge 的单 worker fallback tag
AGENT_JUDGE_MODEL_TAG="${AGENT_JUDGE_MODEL_TAG:-judge-deepseek-001}"
# AGENT_JUDGE_REQUEST_INTERVAL:
# - judge 每个 worker 自己的 API 间隔，单位秒
AGENT_JUDGE_REQUEST_INTERVAL="${AGENT_JUDGE_REQUEST_INTERVAL:-1}"
# AGENT_JUDGE_MAX_RETRIES:
# - judge 最大重试次数
AGENT_JUDGE_MAX_RETRIES="${AGENT_JUDGE_MAX_RETRIES:-3}"
# AGENT_JUDGE_TEMPERATURE:
# - judge 温度，建议固定 0.0
AGENT_JUDGE_TEMPERATURE="${AGENT_JUDGE_TEMPERATURE:-0.0}"

# ======================================================================
# Compare 参数
# 这一段控制 GT-vs-Agent 对比匹配
# ======================================================================

# COMPARE_L2_THRESHOLD:
# - 兼容保留字段
# - 现在 compare 的 belief/desire semantic match 已经改成 full-volume LLM judge
# - 这个阈值不再主导最终匹配
COMPARE_L2_THRESHOLD="${COMPARE_L2_THRESHOLD:-0.6}"
# COMPARE_L3_RANGE_LOW / HIGH:
# - 兼容保留字段
# - 现在不再用它们决定是否调用 LLM
COMPARE_L3_RANGE_LOW="${COMPARE_L3_RANGE_LOW:-0.3}"
COMPARE_L3_RANGE_HIGH="${COMPARE_L3_RANGE_HIGH:-0.7}"
# COMPARE_TEMPERATURE:
# - compare semantic judge 温度
COMPARE_TEMPERATURE="${COMPARE_TEMPERATURE:-0.0}"
# COMPARE_REQUEST_INTERVAL:
# - compare 每个 worker 自己的 API 间隔
# - belief / desire semantic compare 都会消耗这里的 judge 调用
COMPARE_REQUEST_INTERVAL="${COMPARE_REQUEST_INTERVAL:-60}"

# ======================================================================
# Benchmark summary / baseline / anti-gaming
# ======================================================================

# BASELINE_RUN_ID:
# - 你要对比的 baseline run 编号
BASELINE_RUN_ID="${BASELINE_RUN_ID:-}"
# BASELINE_RUN_ROOT:
# - 也可以直接填 baseline run 的路径
BASELINE_RUN_ROOT="${BASELINE_RUN_ROOT:-}"
# ENABLE_SIGNIFICANCE:
# - 1 = 计算 paired significance
ENABLE_SIGNIFICANCE="${ENABLE_SIGNIFICANCE:-1}"
# ENABLE_GUARDRAIL_AUDIT:
# - 1 = 跑 anti-gaming 审计
ENABLE_GUARDRAIL_AUDIT="${ENABLE_GUARDRAIL_AUDIT:-1}"
# AUDIT_MODEL_TAG:
# - anti-gaming 审计用哪个 LLM judge
AUDIT_MODEL_TAG="${AUDIT_MODEL_TAG:-}"
# AUDIT_SAMPLE_SIZE:
# - anti-gaming 审计抽多少条新增 matched belief
AUDIT_SAMPLE_SIZE="${AUDIT_SAMPLE_SIZE:-40}"
# AUDIT_REQUEST_INTERVAL:
# - audit judge 的请求间隔，单位秒
AUDIT_REQUEST_INTERVAL="${AUDIT_REQUEST_INTERVAL:-60}"

export RUN_MODE SPLIT_NAME MONITOR_INTERVAL

STAGE_ORDER=(gt_extract agent_extract agent_proxy compare metrics benchmark_summary)

run_parallel_gt_extract() {
    local output_dir="${RUN_ROOT}/gt_extract"
    local summary_path="${RUN_ROOT}/manifest/gt_extract_summary.json"
    local main_log="${RUN_ROOT}/logs/gt_extract.log"
    local logs_dir="${RUN_ROOT}/logs/gt_extract"
    mkdir -p "$output_dir" "$logs_dir"
    : > "$main_log"

    local worker_count="${#GT_EXTRACT_API_KEYS[@]}"
    if [ "$worker_count" -le 1 ]; then
        local model_tag="${GT_EXTRACT_API_KEYS[0]}"
        bdi_run_stage \
            "gt_extract" \
            "$output_dir" \
            "$summary_path" \
            env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="gt_extract" SUMMARY_PATH="$summary_path" \
                LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/gt_extract.json" SPLIT_NAME="$SPLIT_NAME" \
                CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$model_tag" MAX_BELIEFS="$GT_MAX_BELIEFS" \
                TEMPERATURE="$GT_TEMPERATURE" REQUEST_INTERVAL="$GT_EXTRACT_REQUEST_INTERVAL" \
                bash "${SCRIPT_DIR}/extract_gt_bdi.sh"
        return
    fi

    local total_gt_rows
    total_gt_rows="$(bdi_count_gt_stage_rows "$CASE_IDS_FILE")"
    local batch_size=$(( (total_gt_rows + worker_count - 1) / worker_count ))
    local effective_worker_count="$worker_count"
    if [ "$total_gt_rows" -lt "$effective_worker_count" ]; then
        effective_worker_count="$total_gt_rows"
    fi
    bdi_set_stage_status "gt_extract" "RUNNING" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
    echo "GT extract parallel workers=${effective_worker_count}" >> "$main_log"

    local pids=()
    local exit_codes=()
    local i=0
    for i in "${!GT_EXTRACT_API_KEYS[@]}"; do
        local batch_id=$((i + 1))
        local tag="${GT_EXTRACT_API_KEYS[$i]}"
        local batch_start=$(( i * batch_size ))
        local this_batch_size="$batch_size"
        if [ "$batch_start" -ge "$total_gt_rows" ]; then
            continue
        fi
        if [ $(( batch_start + this_batch_size )) -gt "$total_gt_rows" ]; then
            this_batch_size=$(( total_gt_rows - batch_start ))
        fi
        local batch_log="${logs_dir}/batch_${batch_id}.log"
        local batch_summary="${output_dir}/batch_${batch_id}/extract_summary.json"
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="gt_extract" SUMMARY_PATH="$batch_summary" \
            LOG_PATH="$batch_log" STATUS_PATH="${RUN_ROOT}/status/gt_extract.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$tag" MAX_BELIEFS="$GT_MAX_BELIEFS" \
            TEMPERATURE="$GT_TEMPERATURE" REQUEST_INTERVAL="$GT_EXTRACT_REQUEST_INTERVAL" \
            BATCH_ID="$batch_id" BATCH_START="$batch_start" BATCH_SIZE="$this_batch_size" \
            bash "${SCRIPT_DIR}/extract_gt_bdi.sh" >"$batch_log" 2>&1 &
        pids+=("$!")
    done
    local remaining="${#pids[@]}"
    while [ "$remaining" -gt 0 ]; do
        remaining=0
        for i in "${!pids[@]}"; do
            if kill -0 "${pids[$i]}" 2>/dev/null; then
                remaining=$((remaining + 1))
            elif [ -z "${exit_codes[$i]:-}" ]; then
                if wait "${pids[$i]}"; then exit_codes[$i]=0; else exit_codes[$i]=$?; fi
            fi
        done
        bdi_render_progress
        echo ""
        echo "GT extract parallel logs: $logs_dir"
        [ "$remaining" -gt 0 ] && sleep "$MONITOR_INTERVAL"
    done
    local failed=0
    for i in "${!exit_codes[@]}"; do
        [ "${exit_codes[$i]}" -ne 0 ] && failed=1
    done
    [ "$failed" -ne 0 ] && { bdi_set_stage_status "gt_extract" "FAILED" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"; return 1; }
    bdi_merge_stage_results "gt_bdi" "$output_dir" "${output_dir}/gt_bdi.jsonl"
    bdi_write_json_summary "$summary_path" "$(python3 - <<'PY' "$output_dir" "$effective_worker_count" "$total_gt_rows"
import json, sys
from pathlib import Path
merged = Path(sys.argv[1]) / 'gt_bdi.jsonl'
rows = sum(1 for _ in merged.open('r', encoding='utf-8')) if merged.exists() else 0
print(json.dumps({'stage':'gt_extract','mode':'parallel','worker_count':int(sys.argv[2]),'selected_rows':int(sys.argv[3]),'merged_output_path':str(merged),'merged_rows':rows}))
PY
)"
    bdi_set_stage_status "gt_extract" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
}

run_parallel_agent_extract() {
    local output_dir="${RUN_ROOT}/agent_extract"
    local summary_path="${RUN_ROOT}/manifest/agent_extract_summary.json"
    local main_log="${RUN_ROOT}/logs/agent_extract.log"
    local logs_dir="${RUN_ROOT}/logs/agent_extract"
    mkdir -p "$output_dir" "$logs_dir"
    : > "$main_log"

    local worker_count="${#AGENT_EXTRACT_API_KEYS[@]}"
    if [ "$worker_count" -le 1 ]; then
        local model_tag="${AGENT_EXTRACT_API_KEYS[0]}"
        bdi_run_stage \
            "agent_extract" \
            "$output_dir" \
            "$summary_path" \
            env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="agent_extract" SUMMARY_PATH="$summary_path" \
                LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/agent_extract.json" SPLIT_NAME="$SPLIT_NAME" \
                CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$model_tag" INPUT_DIR="$AGENT_INPUT_DIR" \
                EXTRACT_MODE="$AGENT_EXTRACT_MODE" TEMPERATURE="$AGENT_EXTRACT_TEMPERATURE" VERIFY_MODE="$AGENT_VERIFY_MODE" \
                QUALITY_PROFILE="$AGENT_QUALITY_PROFILE" VERIFY_QUALITY_PROFILE="$AGENT_VERIFY_QUALITY_PROFILE" \
                MAX_BELIEFS_PER_TURN="$AGENT_MAX_BELIEFS_PER_TURN" BELIEF_MIN_OVERLAP="$AGENT_BELIEF_MIN_OVERLAP" \
                EVIDENCE_CONTEXT_TOP_K="$AGENT_EVIDENCE_CONTEXT_TOP_K" CANDIDATE_TOP_K="$AGENT_CANDIDATE_TOP_K" \
                SUPPORT_TAU="$AGENT_SUPPORT_TAU" PARTIAL_TAU="$AGENT_PARTIAL_TAU" LINK_POLICY="$AGENT_LINK_POLICY" \
                SUPPORT_LABELS="$AGENT_SUPPORT_LABELS" REQUEST_INTERVAL="$AGENT_REQUEST_INTERVAL" MAX_RETRIES="$AGENT_MAX_RETRIES" \
                bash "${SCRIPT_DIR}/extract_agent_bdi.sh"
        return
    fi

    local total_cases
    total_cases="$(bdi_count_case_ids "$CASE_IDS_FILE")"
    local batch_size=$(( (total_cases + worker_count - 1) / worker_count ))
    local effective_worker_count="$worker_count"
    if [ "$total_cases" -lt "$effective_worker_count" ]; then
        effective_worker_count="$total_cases"
    fi
    bdi_set_stage_status "agent_extract" "RUNNING" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
    echo "Agent extract parallel workers=${effective_worker_count}" >> "$main_log"

    local pids=()
    local exit_codes=()
    local i=0
    for i in "${!AGENT_EXTRACT_API_KEYS[@]}"; do
        local batch_id=$((i + 1))
        local tag="${AGENT_EXTRACT_API_KEYS[$i]}"
        local batch_start=$(( i * batch_size ))
        local this_max_cases="$batch_size"
        if [ "$batch_start" -ge "$total_cases" ]; then
            continue
        fi
        if [ $(( batch_start + this_max_cases )) -gt "$total_cases" ]; then
            this_max_cases=$(( total_cases - batch_start ))
        fi
        local batch_log="${logs_dir}/batch_${batch_id}.log"
        local batch_summary="${output_dir}/batch_${batch_id}/extract_summary.json"
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="agent_extract" SUMMARY_PATH="$batch_summary" \
            LOG_PATH="$batch_log" STATUS_PATH="${RUN_ROOT}/status/agent_extract.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$tag" INPUT_DIR="$AGENT_INPUT_DIR" \
            EXTRACT_MODE="$AGENT_EXTRACT_MODE" TEMPERATURE="$AGENT_EXTRACT_TEMPERATURE" VERIFY_MODE="$AGENT_VERIFY_MODE" \
            QUALITY_PROFILE="$AGENT_QUALITY_PROFILE" VERIFY_QUALITY_PROFILE="$AGENT_VERIFY_QUALITY_PROFILE" \
            MAX_BELIEFS_PER_TURN="$AGENT_MAX_BELIEFS_PER_TURN" BELIEF_MIN_OVERLAP="$AGENT_BELIEF_MIN_OVERLAP" \
            EVIDENCE_CONTEXT_TOP_K="$AGENT_EVIDENCE_CONTEXT_TOP_K" CANDIDATE_TOP_K="$AGENT_CANDIDATE_TOP_K" \
            SUPPORT_TAU="$AGENT_SUPPORT_TAU" PARTIAL_TAU="$AGENT_PARTIAL_TAU" LINK_POLICY="$AGENT_LINK_POLICY" \
            SUPPORT_LABELS="$AGENT_SUPPORT_LABELS" REQUEST_INTERVAL="$AGENT_REQUEST_INTERVAL" MAX_RETRIES="$AGENT_MAX_RETRIES" \
            BATCH_ID="$batch_id" BATCH_START="$batch_start" MAX_CASES="$this_max_cases" \
            bash "${SCRIPT_DIR}/extract_agent_bdi.sh" >"$batch_log" 2>&1 &
        pids+=("$!")
    done
    local remaining="${#pids[@]}"
    while [ "$remaining" -gt 0 ]; do
        remaining=0
        for i in "${!pids[@]}"; do
            if kill -0 "${pids[$i]}" 2>/dev/null; then
                remaining=$((remaining + 1))
            elif [ -z "${exit_codes[$i]:-}" ]; then
                if wait "${pids[$i]}"; then exit_codes[$i]=0; else exit_codes[$i]=$?; fi
            fi
        done
        bdi_render_progress
        echo ""
        echo "Agent extract parallel logs: $logs_dir"
        [ "$remaining" -gt 0 ] && sleep "$MONITOR_INTERVAL"
    done
    local failed=0
    for i in "${!exit_codes[@]}"; do
        [ "${exit_codes[$i]}" -ne 0 ] && failed=1
    done
    [ "$failed" -ne 0 ] && { bdi_set_stage_status "agent_extract" "FAILED" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"; return 1; }
    # 每个并行 session 都要把 agent_extract 的全部中间产物 merge 回当前 session 根目录，
    # 后续的 agent_proxy / compare / benchmark summary 都直接读取这些 session 级聚合文件。
    bdi_merge_stage_results "agent_cases" "$output_dir" "${output_dir}/bdi_cases_from_output.jsonl"
    bdi_merge_stage_results "agent_raw_traces" "$output_dir" "${output_dir}/bdi_raw_traces_from_output.jsonl"
    bdi_merge_stage_results "agent_extracted" "$output_dir" "${output_dir}/bdi_extracted_from_output.jsonl"
    bdi_merge_stage_results "agent_verified" "$output_dir" "${output_dir}/bdi_verified_from_output.jsonl"
    bdi_merge_stage_results "agent_bdi" "$output_dir" "${output_dir}/bdi_agent_traces_from_output.jsonl"
    bdi_write_json_summary "$summary_path" "$(python3 - <<'PY' "$output_dir" "$effective_worker_count" "$total_cases"
import json, sys
from pathlib import Path
output_dir = Path(sys.argv[1])
merged_files = {
    'cases_path': output_dir / 'bdi_cases_from_output.jsonl',
    'raw_traces_path': output_dir / 'bdi_raw_traces_from_output.jsonl',
    'extracted_path': output_dir / 'bdi_extracted_from_output.jsonl',
    'verified_path': output_dir / 'bdi_verified_from_output.jsonl',
    'agent_traces_path': output_dir / 'bdi_agent_traces_from_output.jsonl',
}
counts = {
    key.replace('_path', '_rows'): (sum(1 for _ in path.open('r', encoding='utf-8')) if path.exists() else 0)
    for key, path in merged_files.items()
}
payload = {
    'stage': 'agent_extract',
    'mode': 'parallel',
    'worker_count': int(sys.argv[2]),
    'selected_cases': int(sys.argv[3]),
}
payload.update({key: str(path) for key, path in merged_files.items()})
payload.update(counts)
print(json.dumps(payload))
PY
)"
    bdi_set_stage_status "agent_extract" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
}

run_parallel_compare() {
    local output_dir="${RUN_ROOT}/compare"
    local summary_path="${RUN_ROOT}/manifest/compare_summary.json"
    local main_log="${RUN_ROOT}/logs/compare.log"
    local logs_dir="${RUN_ROOT}/logs/compare"
    mkdir -p "$output_dir" "$logs_dir"
    : > "$main_log"

    local worker_count="${#COMPARE_API_KEYS[@]}"
    if [ "$worker_count" -le 1 ]; then
        local model_tag="${COMPARE_API_KEYS[0]}"
        bdi_run_stage \
            "compare" \
            "$output_dir" \
            "$summary_path" \
            env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="compare" SUMMARY_PATH="$summary_path" \
                LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/compare.json" SPLIT_NAME="$SPLIT_NAME" \
                CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$model_tag" L2_THRESHOLD="$COMPARE_L2_THRESHOLD" \
                L3_RANGE_LOW="$COMPARE_L3_RANGE_LOW" L3_RANGE_HIGH="$COMPARE_L3_RANGE_HIGH" \
                TEMPERATURE="$COMPARE_TEMPERATURE" REQUEST_INTERVAL="$COMPARE_REQUEST_INTERVAL" \
                bash "${SCRIPT_DIR}/compare_bdi.sh"
        return
    fi

    local total_cases
    total_cases="$(bdi_count_case_ids "$CASE_IDS_FILE")"
    local batch_size=$(( (total_cases + worker_count - 1) / worker_count ))
    local effective_worker_count="$worker_count"
    if [ "$total_cases" -lt "$effective_worker_count" ]; then
        effective_worker_count="$total_cases"
    fi
    bdi_set_stage_status "compare" "RUNNING" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
    echo "Compare parallel workers=${effective_worker_count}" >> "$main_log"

    local pids=()
    local exit_codes=()
    local i=0
    for i in "${!COMPARE_API_KEYS[@]}"; do
        local batch_id=$((i + 1))
        local tag="${COMPARE_API_KEYS[$i]}"
        local batch_start=$(( i * batch_size ))
        local this_batch_size="$batch_size"
        if [ "$batch_start" -ge "$total_cases" ]; then
            continue
        fi
        if [ $(( batch_start + this_batch_size )) -gt "$total_cases" ]; then
            this_batch_size=$(( total_cases - batch_start ))
        fi
        local batch_log="${logs_dir}/batch_${batch_id}.log"
        local batch_summary="${output_dir}/batch_${batch_id}/compare_summary.json"
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="compare" SUMMARY_PATH="$batch_summary" \
            LOG_PATH="$batch_log" STATUS_PATH="${RUN_ROOT}/status/compare.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$tag" L2_THRESHOLD="$COMPARE_L2_THRESHOLD" \
            L3_RANGE_LOW="$COMPARE_L3_RANGE_LOW" L3_RANGE_HIGH="$COMPARE_L3_RANGE_HIGH" \
            TEMPERATURE="$COMPARE_TEMPERATURE" REQUEST_INTERVAL="$COMPARE_REQUEST_INTERVAL" \
            BATCH_ID="$batch_id" BATCH_START="$batch_start" BATCH_SIZE="$this_batch_size" \
            bash "${SCRIPT_DIR}/compare_bdi.sh" >"$batch_log" 2>&1 &
        pids+=("$!")
    done
    local remaining="${#pids[@]}"
    while [ "$remaining" -gt 0 ]; do
        remaining=0
        for i in "${!pids[@]}"; do
            if kill -0 "${pids[$i]}" 2>/dev/null; then
                remaining=$((remaining + 1))
            elif [ -z "${exit_codes[$i]:-}" ]; then
                if wait "${pids[$i]}"; then exit_codes[$i]=0; else exit_codes[$i]=$?; fi
            fi
        done
        bdi_render_progress
        echo ""
        echo "Compare parallel logs: $logs_dir"
        [ "$remaining" -gt 0 ] && sleep "$MONITOR_INTERVAL"
    done
    local failed=0
    for i in "${!exit_codes[@]}"; do
        [ "${exit_codes[$i]}" -ne 0 ] && failed=1
    done
    [ "$failed" -ne 0 ] && { bdi_set_stage_status "compare" "FAILED" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"; return 1; }
    bdi_merge_stage_results "comparison" "$output_dir" "${output_dir}/comparison.jsonl"
    bdi_write_json_summary "$summary_path" "$(python3 - <<'PY' "$output_dir" "$effective_worker_count" "$total_cases"
import json, sys
from pathlib import Path
merged = Path(sys.argv[1]) / 'comparison.jsonl'
rows = sum(1 for _ in merged.open('r', encoding='utf-8')) if merged.exists() else 0
print(json.dumps({'stage':'compare','mode':'parallel','worker_count':int(sys.argv[2]),'selected_cases':int(sys.argv[3]),'merged_output_path':str(merged),'merged_rows':rows}))
PY
)"
    bdi_set_stage_status "compare" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
}

run_parallel_agent_proxy() {
    local output_dir="${RUN_ROOT}/agent_proxy"
    local summary_path="${RUN_ROOT}/manifest/agent_proxy_summary.json"
    local main_log="${RUN_ROOT}/logs/agent_proxy.log"
    local logs_dir="${RUN_ROOT}/logs/agent_proxy"
    mkdir -p "$output_dir" "$logs_dir"
    : > "$main_log"

    if [ "$ENABLE_AGENT_PROXY" != "1" ]; then
        bdi_skip_stage "agent_proxy" "$output_dir" "$summary_path"
        return
    fi

    local judge_mode="rule_only"
    if [ "$ENABLE_AGENT_SEMANTIC_JUDGE" = "1" ]; then
        judge_mode="hybrid"
    fi

    local judge_keys=("${AGENT_JUDGE_API_KEYS[@]}")
    if [ "${#judge_keys[@]}" -eq 0 ]; then
        judge_keys=("${AGENT_EXTRACT_API_KEYS[@]}")
    fi
    if [ -z "$AGENT_JUDGE_MODEL_TAG" ] && [ "${#judge_keys[@]}" -gt 0 ]; then
        AGENT_JUDGE_MODEL_TAG="${judge_keys[0]}"
    fi

    local worker_count="${#judge_keys[@]}"
    if [ "$worker_count" -le 1 ]; then
        local model_tag="${AGENT_JUDGE_MODEL_TAG:-${judge_keys[0]}}"
        bdi_run_stage \
            "agent_proxy" \
            "$output_dir" \
            "$summary_path" \
            env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="agent_proxy" SUMMARY_PATH="$summary_path" \
                LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/agent_proxy.json" SPLIT_NAME="$SPLIT_NAME" \
                CASE_IDS_FILE="$CASE_IDS_FILE" AGENT_PROXY_JUDGE_MODE="$judge_mode" \
                AGENT_JUDGE_MODEL_TAG="$model_tag" AGENT_JUDGE_REQUEST_INTERVAL="$AGENT_JUDGE_REQUEST_INTERVAL" \
                AGENT_JUDGE_MAX_RETRIES="$AGENT_JUDGE_MAX_RETRIES" AGENT_JUDGE_TEMPERATURE="$AGENT_JUDGE_TEMPERATURE" \
                AGENT_PROXY_HARD_FAIL_POLICY="$AGENT_PROXY_HARD_FAIL_POLICY" \
                AGENT_PROXY_MAX_BELIEFS_PER_CASE="$AGENT_PROXY_MAX_BELIEFS_PER_CASE" \
                bash "${SCRIPT_DIR}/eval_agent_proxy.sh"
        return
    fi

    local total_cases
    total_cases="$(bdi_count_case_ids "$CASE_IDS_FILE")"
    local batch_size=$(( (total_cases + worker_count - 1) / worker_count ))
    local effective_worker_count="$worker_count"
    if [ "$total_cases" -lt "$effective_worker_count" ]; then
        effective_worker_count="$total_cases"
    fi
    bdi_set_stage_status "agent_proxy" "RUNNING" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
    echo "Agent proxy parallel workers=${effective_worker_count}" >> "$main_log"

    local pids=()
    local exit_codes=()
    local i=0
    for i in "${!judge_keys[@]}"; do
        local batch_id=$((i + 1))
        local tag="${judge_keys[$i]}"
        local batch_start=$(( i * batch_size ))
        local this_batch_size="$batch_size"
        if [ "$batch_start" -ge "$total_cases" ]; then
            continue
        fi
        if [ $(( batch_start + this_batch_size )) -gt "$total_cases" ]; then
            this_batch_size=$(( total_cases - batch_start ))
        fi
        local batch_log="${logs_dir}/batch_${batch_id}.log"
        local batch_summary="${output_dir}/judge_batches/batch_${batch_id}/stage_summary.json"
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="agent_proxy" SUMMARY_PATH="$batch_summary" \
            LOG_PATH="$batch_log" STATUS_PATH="${RUN_ROOT}/status/agent_proxy.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" AGENT_PROXY_JUDGE_MODE="$judge_mode" \
            AGENT_JUDGE_MODEL_TAG="$tag" AGENT_JUDGE_REQUEST_INTERVAL="$AGENT_JUDGE_REQUEST_INTERVAL" \
            AGENT_JUDGE_MAX_RETRIES="$AGENT_JUDGE_MAX_RETRIES" AGENT_JUDGE_TEMPERATURE="$AGENT_JUDGE_TEMPERATURE" \
            AGENT_PROXY_HARD_FAIL_POLICY="$AGENT_PROXY_HARD_FAIL_POLICY" \
            AGENT_PROXY_MAX_BELIEFS_PER_CASE="$AGENT_PROXY_MAX_BELIEFS_PER_CASE" \
            BATCH_ID="$batch_id" BATCH_START="$batch_start" BATCH_SIZE="$this_batch_size" \
            bash "${SCRIPT_DIR}/eval_agent_proxy.sh" >"$batch_log" 2>&1 &
        pids+=("$!")
    done

    local remaining="${#pids[@]}"
    while [ "$remaining" -gt 0 ]; do
        remaining=0
        for i in "${!pids[@]}"; do
            if kill -0 "${pids[$i]}" 2>/dev/null; then
                remaining=$((remaining + 1))
            elif [ -z "${exit_codes[$i]:-}" ]; then
                if wait "${pids[$i]}"; then exit_codes[$i]=0; else exit_codes[$i]=$?; fi
            fi
        done
        bdi_render_progress
        echo ""
        echo "Agent proxy parallel logs: $logs_dir"
        [ "$remaining" -gt 0 ] && sleep "$MONITOR_INTERVAL"
    done
    local failed=0
    for i in "${!exit_codes[@]}"; do
        [ "${exit_codes[$i]}" -ne 0 ] && failed=1
    done
    [ "$failed" -ne 0 ] && { bdi_set_stage_status "agent_proxy" "FAILED" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"; return 1; }

    bdi_merge_stage_results "semantic_case" "${output_dir}/judge_batches" "${output_dir}/semantic_case.jsonl"
    bdi_merge_stage_results "agent_proxy_case" "${output_dir}/judge_batches" "${output_dir}/agent_proxy_case.jsonl"
    python3 - <<'PY' "$output_dir" "$AGENT_JUDGE_MODEL_TAG"
import json
import sys
from pathlib import Path

from bdi_bench.agent_proxy_eval import evaluate_agent_proxy
from bdi_bench.agent_semantic_eval import summarize_agent_semantics

output_dir = Path(sys.argv[1])
judge_model_tag = sys.argv[2] if sys.argv[2] else None
semantic_case_path = output_dir / "semantic_case.jsonl"
proxy_case_path = output_dir / "agent_proxy_case.jsonl"
semantic_summary = summarize_agent_semantics(
    case_output_path=str(semantic_case_path),
    summary_output_path=str(output_dir / "semantic_summary.json"),
    judge_model_tag=judge_model_tag,
)
proxy_summary = evaluate_agent_proxy(
    verified_path=str(Path(output_dir).parent / "agent_extract" / "bdi_verified_from_output.jsonl"),
    semantic_case_path=str(semantic_case_path),
    case_output_path=str(proxy_case_path),
    summary_output_path=str(output_dir / "agent_proxy_summary.json"),
)
print(json.dumps({"semantic_summary": semantic_summary, "agent_proxy_summary": proxy_summary}, ensure_ascii=False))
PY
    bdi_write_json_summary "$summary_path" "$(python3 - <<'PY' "$output_dir" "$effective_worker_count" "$total_cases"
import json, sys
from pathlib import Path

payload = {
    "stage": "agent_proxy",
    "mode": "parallel",
    "worker_count": int(sys.argv[2]),
    "selected_cases": int(sys.argv[3]),
    "semantic_case_path": str(Path(sys.argv[1]) / "semantic_case.jsonl"),
    "semantic_summary_path": str(Path(sys.argv[1]) / "semantic_summary.json"),
    "agent_proxy_case_path": str(Path(sys.argv[1]) / "agent_proxy_case.jsonl"),
    "agent_proxy_summary_path": str(Path(sys.argv[1]) / "agent_proxy_summary.json"),
}
print(json.dumps(payload))
PY
)"
    bdi_set_stage_status "agent_proxy" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
}

bdi_init_run_context "$RUN_MODE" "$SPLIT_NAME"
bdi_prepare_case_ids "$SPLIT_NAME" "${RUN_ROOT}/manifest/${SPLIT_NAME}_case_ids.txt"

echo "=========================================="
echo "Benchmark Outer Loop"
echo "=========================================="
echo "Run ID:           $RUN_ID"
echo "Run Root:         $RUN_ROOT"
echo "Split Name:       $SPLIT_NAME"
echo "Case IDs File:    $CASE_IDS_FILE"
echo "Monitor Interval: ${MONITOR_INTERVAL}s"
echo "GT Workers:       ${#GT_EXTRACT_API_KEYS[@]}"
echo "Agent Workers:    ${#AGENT_EXTRACT_API_KEYS[@]}"
echo "Agent Judge On:   ${ENABLE_AGENT_PROXY}"
echo "Compare Workers:  ${#COMPARE_API_KEYS[@]}"
echo "=========================================="

run_parallel_gt_extract
run_parallel_agent_extract
run_parallel_agent_proxy
run_parallel_compare

bdi_run_stage \
    "metrics" \
    "${RUN_ROOT}/metrics" \
    "${RUN_ROOT}/manifest/metrics_stage_summary.json" \
    env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="metrics" SUMMARY_PATH="${RUN_ROOT}/manifest/metrics_stage_summary.json" \
        LOG_PATH="${RUN_ROOT}/logs/metrics.log" STATUS_PATH="${RUN_ROOT}/status/metrics.json" SPLIT_NAME="$SPLIT_NAME" \
        CASE_IDS_FILE="$CASE_IDS_FILE" bash "${SCRIPT_DIR}/eval_metrics.sh"

bdi_run_stage \
    "benchmark_summary" \
    "${RUN_ROOT}/benchmark_summary" \
    "${RUN_ROOT}/manifest/benchmark_summary_stage_summary.json" \
    env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="benchmark_summary" SUMMARY_PATH="${RUN_ROOT}/manifest/benchmark_summary_stage_summary.json" \
        LOG_PATH="${RUN_ROOT}/logs/benchmark_summary.log" STATUS_PATH="${RUN_ROOT}/status/benchmark_summary.json" SPLIT_NAME="$SPLIT_NAME" \
        CASE_IDS_FILE="$CASE_IDS_FILE" BASELINE_RUN_ID="$BASELINE_RUN_ID" BASELINE_RUN_ROOT="$BASELINE_RUN_ROOT" \
        ENABLE_GUARDRAIL_AUDIT="$ENABLE_GUARDRAIL_AUDIT" AUDIT_MODEL_TAG="$AUDIT_MODEL_TAG" AUDIT_SAMPLE_SIZE="$AUDIT_SAMPLE_SIZE" \
        AUDIT_REQUEST_INTERVAL="$AUDIT_REQUEST_INTERVAL" bash "${SCRIPT_DIR}/eval_benchmark_summary.sh"

bdi_render_progress
echo ""
echo "Run complete."
echo "Run root:                 $RUN_ROOT"
echo "GT extract output:        $RUN_ROOT/gt_extract/gt_bdi.jsonl"
echo "Agent traces:             $RUN_ROOT/agent_extract/bdi_agent_traces_from_output.jsonl"
echo "Agent proxy summary:      $RUN_ROOT/agent_proxy/agent_proxy_summary.json"
echo "Comparison:               $RUN_ROOT/compare/comparison.jsonl"
echo "Metrics summary:          $RUN_ROOT/metrics/gt_metrics_summary.json"
echo "Benchmark summary:        $RUN_ROOT/benchmark_summary/benchmark_summary.json"
echo "Run manifest:             $RUN_MANIFEST_PATH"
