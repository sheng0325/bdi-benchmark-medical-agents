#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

# ======================================================================
# ★ 配置区 - 日常只改这里 ★
# ======================================================================
#
# 这是 Agent 内循环入口：
#   agent_extract -> agent_proxy
#
# 你日常主要只需要改下面这段。每个参数前面都写了作用。
# 推荐顺序：
#   1) 先看 SPLIT_NAME / session 并行 key
#   2) 再看 agent_extract 参数
#   3) 最后看 agent semantic judge / agent_proxy 参数
# ======================================================================
RUN_MODE="agent_proxy"
# SPLIT_NAME:
# - 这次跑哪个 case 子集
# - pilot: 小样本快速验证
# - dev: 中等规模验证
# - confirmatory: 更大规模验证
SPLIT_NAME="${SPLIT_NAME:-pilot}"
# MONITOR_INTERVAL:
# - 终端进度面板刷新间隔，单位秒
# - 越小刷新越频繁
MONITOR_INTERVAL="${MONITOR_INTERVAL:-10}"

# SESSION_API_KEYS:
# - 当前 session 共用的一组提取 key
# - agent_extract 默认直接复用这组 key
# - 你日常只改这一组即可
SESSION_API_KEYS=(
    "zhongzhuan-deepseek-v3.2-001"
    "zhongzhuan-deepseek-v3.2-002"
    "zhongzhuan-deepseek-v3.2-003"
    "zhongzhuan-deepseek-v3.2-004"
    "zhongzhuan-deepseek-v3.2-005"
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
AGENT_EXTRACT_API_KEYS=("${SESSION_API_KEYS[@]}")

# AGENT_JUDGE_API_KEYS:
# - agent semantic judge 阶段专门用的并行 worker 列表
# - judge 阶段默认使用你给的 judge-deepseek-001 到 010
# - 如果你删成空数组，代码会自动复用 AGENT_EXTRACT_API_KEYS
AGENT_JUDGE_API_KEYS=(
    "zhongzhuan-deepseek-v3.2-001"
    "zhongzhuan-deepseek-v3.2-002"
    "zhongzhuan-deepseek-v3.2-003"
    "zhongzhuan-deepseek-v3.2-004"
    "zhongzhuan-deepseek-v3.2-005"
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

# ======================================================================
# Agent extract 参数
# 这一段控制“从原始对话日志抽 Agent BDI”
# ======================================================================

# AGENT_INPUT_DIR:
# - 原始对话输入目录
# - 你换实验目录、模型输出目录时通常改这里
AGENT_INPUT_DIR="${AGENT_INPUT_DIR:-output/MAC/inital/deepseek-chat/4-10/1}"
# AGENT_EXTRACT_MODE:
# - llm: 用 LLM 抽取
# - rule: 规则模式（一般只用于调试）
AGENT_EXTRACT_MODE="${AGENT_EXTRACT_MODE:-llm}"
# AGENT_EXTRACT_TEMPERATURE:
# - agent_extract 自己的 LLM temperature
# - 这个只影响“Agent BDI 抽取”
# - 不影响后面的 semantic judge
# - 一般建议从 0.0 / 0.1 / 0.2 这几档试
AGENT_EXTRACT_TEMPERATURE="${AGENT_EXTRACT_TEMPERATURE:-0.0}"
# AGENT_VERIFY_MODE:
# - lexical: 规则/词面验证，便宜且快
# - llm: LLM 验证，更慢更贵
AGENT_VERIFY_MODE="${AGENT_VERIFY_MODE:-lexical}"
# AGENT_QUALITY_PROFILE:
# - 抽取阶段的 profile 名称
AGENT_QUALITY_PROFILE="${AGENT_QUALITY_PROFILE:-eval_balanced}"
# AGENT_VERIFY_QUALITY_PROFILE:
# - verify 阶段的 profile 名称
AGENT_VERIFY_QUALITY_PROFILE="${AGENT_VERIFY_QUALITY_PROFILE:-eval_balanced}"
# AGENT_MAX_BELIEFS_PER_TURN:
# - 每个 turn 最多保留多少条 belief
# - 调大更容易提高召回，但也更容易噪声/刷分
AGENT_MAX_BELIEFS_PER_TURN="${AGENT_MAX_BELIEFS_PER_TURN:-6}"
# AGENT_BELIEF_MIN_OVERLAP:
# - belief 与 evidence 的最小 overlap 阈值
# - 越高越严格，belief 会更少
AGENT_BELIEF_MIN_OVERLAP="${AGENT_BELIEF_MIN_OVERLAP:-0.55}"
# AGENT_EVIDENCE_CONTEXT_TOP_K:
# - 抽取 prompt 注入多少条 evidence 候选
AGENT_EVIDENCE_CONTEXT_TOP_K="${AGENT_EVIDENCE_CONTEXT_TOP_K:-12}"
# AGENT_CANDIDATE_TOP_K:
# - verify 阶段最多检查多少条 evidence 候选
AGENT_CANDIDATE_TOP_K="${AGENT_CANDIDATE_TOP_K:-10}"
# AGENT_SUPPORT_TAU:
# - verification score 达到多少算 supported
AGENT_SUPPORT_TAU="${AGENT_SUPPORT_TAU:-0.70}"
# AGENT_PARTIAL_TAU:
# - verification score 达到多少算 partial
AGENT_PARTIAL_TAU="${AGENT_PARTIAL_TAU:-0.45}"
# AGENT_LINK_POLICY:
# - strict / trace
# - strict 更严格，trace 更宽松
AGENT_LINK_POLICY="${AGENT_LINK_POLICY:-strict}"
# AGENT_SUPPORT_LABELS:
# - build agent trace 时保留哪些 support label
# - 默认只保留 supported
AGENT_SUPPORT_LABELS="${AGENT_SUPPORT_LABELS:-supported}"
# AGENT_REQUEST_INTERVAL:
# - agent_extract 每个 worker 自己的 API 间隔，单位秒
AGENT_REQUEST_INTERVAL="${AGENT_REQUEST_INTERVAL:-1}"
# AGENT_MAX_RETRIES:
# - agent_extract 单请求最大重试次数
AGENT_MAX_RETRIES="${AGENT_MAX_RETRIES:-5}"

# ======================================================================
# Agent proxy / semantic judge 参数
# 这一段控制“agent 提取结果的内循环评估”
# ======================================================================

# ENABLE_AGENT_PROXY:
# - 1 = 跑 agent_proxy
# - 0 = 跳过 agent_proxy 阶段
ENABLE_AGENT_PROXY="${ENABLE_AGENT_PROXY:-1}"
# ENABLE_AGENT_SEMANTIC_JUDGE:
# - 1 = 开启全量 LLM semantic judge
# - 0 = 不调用 judge，只走 rule_only fallback
ENABLE_AGENT_SEMANTIC_JUDGE="${ENABLE_AGENT_SEMANTIC_JUDGE:-1}"
# AGENT_PROXY_HARD_FAIL_POLICY:
# - hard fail 时怎么处理该 case
# - zero_score = 直接把该 case 的 proxy 分数压成 0
AGENT_PROXY_HARD_FAIL_POLICY="${AGENT_PROXY_HARD_FAIL_POLICY:-zero_score}"
# AGENT_PROXY_MAX_BELIEFS_PER_CASE:
# - agent_proxy 中单个 case 允许的 belief 上限
AGENT_PROXY_MAX_BELIEFS_PER_CASE="${AGENT_PROXY_MAX_BELIEFS_PER_CASE:-30}"
# AGENT_JUDGE_MODEL_TAG:
# - judge 的单 worker fallback tag
# - 正常并行时优先使用 AGENT_JUDGE_API_KEYS
AGENT_JUDGE_MODEL_TAG="${AGENT_JUDGE_MODEL_TAG:-judge-deepseek-001}"
# AGENT_JUDGE_REQUEST_INTERVAL:
# - judge 每个 worker 自己的 API 间隔，单位秒
AGENT_JUDGE_REQUEST_INTERVAL="${AGENT_JUDGE_REQUEST_INTERVAL:-60}"
# AGENT_JUDGE_MAX_RETRIES:
# - judge 单请求最大重试次数
AGENT_JUDGE_MAX_RETRIES="${AGENT_JUDGE_MAX_RETRIES:-3}"
# AGENT_JUDGE_TEMPERATURE:
# - judge 温度，建议固定 0.0，保证稳定
AGENT_JUDGE_TEMPERATURE="${AGENT_JUDGE_TEMPERATURE:-0.0}"

export RUN_MODE SPLIT_NAME MONITOR_INTERVAL

STAGE_ORDER=(agent_extract agent_proxy)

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
    # 后续的 agent_proxy / benchmark summary 都直接读取这些 session 级聚合文件。
    bdi_merge_stage_results "agent_cases" "$output_dir" "${output_dir}/bdi_cases_from_output.jsonl"
    bdi_merge_stage_results "agent_raw_traces" "$output_dir" "${output_dir}/bdi_raw_traces_from_output.jsonl"
    bdi_merge_stage_results "agent_extracted" "$output_dir" "${output_dir}/bdi_extracted_from_output.jsonl"
    bdi_merge_stage_results "agent_verified" "$output_dir" "${output_dir}/bdi_verified_from_output.jsonl"
    bdi_merge_stage_results "agent_bdi" "$output_dir" "${output_dir}/bdi_agent_traces_from_output.jsonl"
    bdi_write_json_summary "$summary_path" "$(python3 - <<'PY' "$output_dir" "$worker_count" "$total_cases"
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
echo "Agent Proxy Inner Loop"
echo "=========================================="
echo "Run ID:           $RUN_ID"
echo "Run Root:         $RUN_ROOT"
echo "Split Name:       $SPLIT_NAME"
echo "Case IDs File:    $CASE_IDS_FILE"
echo "Monitor Interval: ${MONITOR_INTERVAL}s"
echo "Agent Workers:    ${#AGENT_EXTRACT_API_KEYS[@]}"
echo "Agent Judge On:   ${ENABLE_AGENT_PROXY}"
echo "=========================================="

run_parallel_agent_extract
run_parallel_agent_proxy

bdi_render_progress
echo ""
echo "Run complete."
echo "Run root:                 $RUN_ROOT"
echo "Agent traces:             $RUN_ROOT/agent_extract/bdi_agent_traces_from_output.jsonl"
echo "Agent semantic summary:   $RUN_ROOT/agent_proxy/semantic_summary.json"
echo "Agent proxy summary:      $RUN_ROOT/agent_proxy/agent_proxy_summary.json"
echo "Run manifest:             $RUN_MANIFEST_PATH"
