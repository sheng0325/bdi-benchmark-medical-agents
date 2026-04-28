#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

# ======================================================================
# ★ 配置区 - 日常只改这里 ★
# ======================================================================
#
# 1. SPLIT_NAME 控制这次跑哪个子集:
#    - pilot: 快速调参，默认 30 cases
#    - dev:   中等规模验证
#    - repeat: 稳定性子集
#
# 2. SESSION_API_KEYS 控制当前 session 的共享提取 key:
#    - 这里写一份就行
#    - GT extract / repeat 默认都复用这组 key
#    - 数组里写几个 tag，就开几个并行 worker
#    - 每个 tag 必须存在于 configs/config_list.json
#    - 如果只保留 1 个 tag，就退化成串行
#
# 3. GT_EXTRACT_REQUEST_INTERVAL / REPEAT_REQUEST_INTERVAL 是“每个 worker 自己的间隔”
#    - 如果你开 3 个并行 worker，那么 3 个 worker 都各自按这个 interval 限流
#
# 4. 用多少 case 优先由 SPLIT_NAME 决定。
#    - 如果你要更少的样本，可以继续去 extract_gt_bdi.sh 改 LIMIT
#    - repeat 阶段想只抽一部分 case，就改 REPEAT_SAMPLE_SIZE
#
# 5. repeatability 现在默认复用“当前 session 已经切好的 CASE_IDS_FILE”。
#    - 也就是说，如果这次 session 跑的是 pilot/dev/某个自定义切分
#    - repeat 就会在同一批 case 上重复抽取，不再另外切一个独立 split
#    - 每个 repeat 也会先分 batch，再按 GT_EXTRACT_API_KEYS 并行，最后 merge
# ======================================================================
RUN_MODE="proxy"
SPLIT_NAME="${SPLIT_NAME:-pilot}"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-10}"

# SESSION_API_KEYS:
# - 当前 session 共用的一组提取 key
# - 你日常只改这一组即可
SESSION_API_KEYS=(
    "zhongzhuan-deepseek-v3.2-005"
    "zhongzhuan-deepseek-v3.2-006"
    "zhongzhuan-deepseek-v3.2-007"
    "zhongzhuan-deepseek-v3.2-008"
    "zhongzhuan-deepseek-v3.2-009"
    "zhongzhuan-deepseek-v3.2-010"
)
GT_EXTRACT_API_KEYS=("${SESSION_API_KEYS[@]}")

# GT 提取阶段参数:
GT_MAX_BELIEFS="${GT_MAX_BELIEFS:-30}"
GT_TEMPERATURE="${GT_TEMPERATURE:-0.1}"
GT_EXTRACT_REQUEST_INTERVAL="${GT_EXTRACT_REQUEST_INTERVAL:-1}"

# GT proxy 阶段参数:
HARD_FAIL_POLICY="${HARD_FAIL_POLICY:-zero_score}"
GT_PROXY_JUDGE_MODE="${GT_PROXY_JUDGE_MODE:-hybrid}"
# hybrid：llm judge， rule：之前的规则模式
# JUDGE_API_KEYS:
# - 为空时默认复用 GT_EXTRACT_API_KEYS
# - 如果你想让 judge 用不同 key，再单独填写
JUDGE_API_KEYS=()
# JUDGE_MODEL_TAG:
# - 仅作为 judge 阶段单 worker fallback
# - 正常并行时优先看 JUDGE_API_KEYS，否则复用 GT_EXTRACT_API_KEYS
JUDGE_MODEL_TAG="${JUDGE_MODEL_TAG:-zhongzhuan-deepseek-v3.2-001}"
JUDGE_REQUEST_INTERVAL="${JUDGE_REQUEST_INTERVAL:-1}"
JUDGE_MAX_RETRIES="${JUDGE_MAX_RETRIES:-3}"
JUDGE_TEMPERATURE="${JUDGE_TEMPERATURE:-0.0}"

# Repeatability 阶段参数:
# REPEAT_MODEL_TAG:
# - 仅作为 repeat 阶段“单 worker fallback”
# - 正常情况下 repeat 会直接复用 GT_EXTRACT_API_KEYS
# - 只有 GT_EXTRACT_API_KEYS 为空时，才退回这个单个 tag
REPEAT_MODEL_TAG="${REPEAT_MODEL_TAG:-zhongzhuan-deepseek-v3.2-002}"
REPEAT_REQUEST_INTERVAL="${REPEAT_REQUEST_INTERVAL:-1}"
REPEAT_K="${REPEAT_K:-3}"
REPEAT_SAMPLE_SIZE="${REPEAT_SAMPLE_SIZE:-0}"
SKIP_REPEAT="${SKIP_REPEAT:-1}"

export RUN_MODE SPLIT_NAME MONITOR_INTERVAL

STAGE_ORDER=(gt_extract gt_proxy repeatability)

run_parallel_gt_extract() {
    local output_dir="${RUN_ROOT}/gt_extract"
    local summary_path="${RUN_ROOT}/manifest/gt_extract_summary.json"
    local main_log="${RUN_ROOT}/logs/gt_extract.log"
    local logs_dir="${RUN_ROOT}/logs/gt_extract"
    mkdir -p "$output_dir" "$logs_dir"
    : > "$main_log"

    local worker_count="${#GT_EXTRACT_API_KEYS[@]}"
    if [ "$worker_count" -le 1 ]; then
        local model_tag="${GT_EXTRACT_API_KEYS[0]:-${REPEAT_MODEL_TAG}}"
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
    bdi_set_stage_status "gt_extract" "RUNNING" "$output_dir" "$summary_path" "$main_log" "parallel workers=${worker_count}"
    {
        echo "GT extract parallel stage"
        echo "Run ID: $RUN_ID"
        echo "Split: $SPLIT_NAME"
        echo "Workers: $worker_count"
        echo "Total GT rows: $total_gt_rows"
        echo "Batch size: $batch_size"
    } >> "$main_log"

    local pids=()
    local exit_codes=()
    local i=0
    local batch_start=0
    local batch_count=0
    for i in "${!GT_EXTRACT_API_KEYS[@]}"; do
        local batch_id=$((i + 1))
        local tag="${GT_EXTRACT_API_KEYS[$i]}"
        batch_start=$(( i * batch_size ))
        local this_batch_size="$batch_size"
        if [ "$batch_id" -eq "$worker_count" ]; then
            this_batch_size=0
        fi
        local batch_log="${logs_dir}/batch_${batch_id}.log"
        local batch_summary="${output_dir}/batch_${batch_id}/extract_summary.json"
        echo "batch_${batch_id}: tag=${tag}, start=${batch_start}, size=${this_batch_size:-all}" >> "$main_log"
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
                if wait "${pids[$i]}"; then
                    exit_codes[$i]=0
                else
                    exit_codes[$i]=$?
                fi
            fi
        done
        bdi_render_progress
        echo ""
        echo "GT extract parallel logs: $logs_dir"
        [ "$remaining" -gt 0 ] && sleep "$MONITOR_INTERVAL"
    done

    local failed=0
    for i in "${!exit_codes[@]}"; do
        if [ "${exit_codes[$i]}" -ne 0 ]; then
            failed=1
        fi
    done
    if [ "$failed" -ne 0 ]; then
        bdi_set_stage_status "gt_extract" "FAILED" "$output_dir" "$summary_path" "$main_log" "parallel workers=${worker_count}"
        return 1
    fi

    bdi_merge_stage_results "gt_bdi" "$output_dir" "${output_dir}/gt_bdi.jsonl"
    batch_count="$(find "$output_dir" -maxdepth 1 -type d -name 'batch_*' | wc -l | tr -d ' ')"
    bdi_write_json_summary "$summary_path" "$(python3 - <<'PY' "$output_dir" "$worker_count" "$total_gt_rows" "$batch_count"
import json, sys
from pathlib import Path
output_dir = Path(sys.argv[1])
merged = output_dir / 'gt_bdi.jsonl'
rows = 0
if merged.exists():
    rows = sum(1 for _ in merged.open('r', encoding='utf-8'))
print(json.dumps({
    'stage': 'gt_extract',
    'mode': 'parallel',
    'worker_count': int(sys.argv[2]),
    'selected_rows': int(sys.argv[3]),
    'batch_count': int(sys.argv[4]),
    'merged_output_path': str(merged),
    'merged_rows': rows,
}))
PY
)"
    bdi_set_stage_status "gt_extract" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "parallel workers=${worker_count}"
}

run_parallel_gt_proxy() {
    local output_dir="${RUN_ROOT}/gt_proxy"
    local summary_path="${RUN_ROOT}/gt_proxy/quality_summary.json"
    local main_log="${RUN_ROOT}/logs/gt_proxy.log"
    local logs_dir="${RUN_ROOT}/logs/gt_proxy"
    local judge_batches_dir="${output_dir}/judge_batches"
    mkdir -p "$output_dir" "$logs_dir" "$judge_batches_dir"
    : > "$main_log"

    local judge_keys=()
    if [ "${#JUDGE_API_KEYS[@]}" -gt 0 ]; then
        judge_keys=("${JUDGE_API_KEYS[@]}")
    else
        judge_keys=("${GT_EXTRACT_API_KEYS[@]}")
    fi

    local worker_count="${#judge_keys[@]}"
    if [ "$GT_PROXY_JUDGE_MODE" = "rule_only" ] || [ "$worker_count" -le 1 ]; then
        local model_tag="${judge_keys[0]:-${JUDGE_MODEL_TAG}}"
        bdi_run_stage \
            "gt_proxy" \
            "$output_dir" \
            "$summary_path" \
            env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="gt_proxy" SUMMARY_PATH="$summary_path" \
                LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/gt_proxy.json" SPLIT_NAME="$SPLIT_NAME" \
                CASE_IDS_FILE="$CASE_IDS_FILE" HARD_FAIL_POLICY="$HARD_FAIL_POLICY" \
                MAX_BELIEFS="$GT_MAX_BELIEFS" \
                GT_PROXY_JUDGE_MODE="$GT_PROXY_JUDGE_MODE" JUDGE_MODEL_TAG="$model_tag" \
                JUDGE_REQUEST_INTERVAL="$JUDGE_REQUEST_INTERVAL" JUDGE_MAX_RETRIES="$JUDGE_MAX_RETRIES" \
                JUDGE_TEMPERATURE="$JUDGE_TEMPERATURE" \
                bash "${SCRIPT_DIR}/eval_gt_quality.sh"
        return
    fi

    local total_cases
    total_cases="$(bdi_count_case_ids "$CASE_IDS_FILE")"
    local batch_size=$(( (total_cases + worker_count - 1) / worker_count ))
    local judge_model_label
    judge_model_label="$(IFS=,; echo "${judge_keys[*]}")"
    bdi_set_stage_status "gt_proxy" "RUNNING" "$output_dir" "$summary_path" "$main_log" "parallel workers=${worker_count}"
    {
        echo "GT proxy parallel stage"
        echo "Run ID: $RUN_ID"
        echo "Split: $SPLIT_NAME"
        echo "Judge mode: $GT_PROXY_JUDGE_MODE"
        echo "Workers: $worker_count"
        echo "Total cases: $total_cases"
        echo "Batch size: $batch_size"
    } >> "$main_log"

    local pids=()
    local exit_codes=()
    local i=0
    for i in "${!judge_keys[@]}"; do
        local batch_id=$((i + 1))
        local tag="${judge_keys[$i]}"
        local batch_start=$(( i * batch_size ))
        local this_batch_size="$batch_size"
        if [ "$batch_id" -eq "$worker_count" ]; then
            this_batch_size=0
        fi
        local batch_log="${logs_dir}/batch_${batch_id}.log"
        local batch_summary="${judge_batches_dir}/batch_${batch_id}/quality_summary.json"
        echo "batch_${batch_id}: tag=${tag}, start=${batch_start}, size=${this_batch_size:-all}" >> "$main_log"
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="gt_proxy" SUMMARY_PATH="$batch_summary" \
            LOG_PATH="$batch_log" STATUS_PATH="${RUN_ROOT}/status/gt_proxy.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" HARD_FAIL_POLICY="$HARD_FAIL_POLICY" \
            MAX_BELIEFS="$GT_MAX_BELIEFS" \
            GT_PROXY_JUDGE_MODE="$GT_PROXY_JUDGE_MODE" JUDGE_MODEL_TAG="$tag" \
            JUDGE_REQUEST_INTERVAL="$JUDGE_REQUEST_INTERVAL" JUDGE_MAX_RETRIES="$JUDGE_MAX_RETRIES" \
            JUDGE_TEMPERATURE="$JUDGE_TEMPERATURE" BATCH_ID="$batch_id" BATCH_START="$batch_start" \
            BATCH_SIZE="$this_batch_size" \
            bash "${SCRIPT_DIR}/eval_gt_quality.sh" >"$batch_log" 2>&1 &
        pids+=("$!")
    done

    local remaining="${#pids[@]}"
    while [ "$remaining" -gt 0 ]; do
        remaining=0
        for i in "${!pids[@]}"; do
            if kill -0 "${pids[$i]}" 2>/dev/null; then
                remaining=$((remaining + 1))
            elif [ -z "${exit_codes[$i]:-}" ]; then
                if wait "${pids[$i]}"; then
                    exit_codes[$i]=0
                else
                    exit_codes[$i]=$?
                fi
            fi
        done
        bdi_render_progress
        echo ""
        echo "GT proxy parallel logs: $logs_dir"
        [ "$remaining" -gt 0 ] && sleep "$MONITOR_INTERVAL"
    done

    local failed=0
    for i in "${!exit_codes[@]}"; do
        if [ "${exit_codes[$i]}" -ne 0 ]; then
            failed=1
        fi
    done
    if [ "$failed" -ne 0 ]; then
        bdi_set_stage_status "gt_proxy" "FAILED" "$output_dir" "$summary_path" "$main_log" "parallel workers=${worker_count}"
        return 1
    fi

    bdi_merge_stage_results "hard_checks" "$judge_batches_dir" "${output_dir}/hard_checks.jsonl"
    bdi_merge_stage_results "quality_case" "$judge_batches_dir" "${output_dir}/quality_case.jsonl"
    python3 - <<'PY' "${output_dir}/quality_case.jsonl" "$summary_path" "$HARD_FAIL_POLICY" "$judge_model_label"
import json
import sys
from bdi_bench.gt_quality_eval import summarize_quality_outputs

summary = summarize_quality_outputs(
    case_output_path=sys.argv[1],
    summary_output_path=sys.argv[2],
    hard_fail_policy=sys.argv[3],
    judge_model_tag=sys.argv[4],
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
    bdi_set_stage_status "gt_proxy" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "parallel workers=${worker_count}"
}

bdi_init_run_context "$RUN_MODE" "$SPLIT_NAME"
bdi_prepare_case_ids "$SPLIT_NAME" "${RUN_ROOT}/manifest/${SPLIT_NAME}_case_ids.txt"

echo "=========================================="
echo "GT Proxy Inner Loop"
echo "=========================================="
echo "Run ID:           $RUN_ID"
echo "Run Root:         $RUN_ROOT"
echo "Split Name:       $SPLIT_NAME"
echo "Case IDs File:    $CASE_IDS_FILE"
echo "Monitor Interval: ${MONITOR_INTERVAL}s"
echo "GT Workers:       ${#GT_EXTRACT_API_KEYS[@]}"
if [ "${#JUDGE_API_KEYS[@]}" -gt 0 ]; then
    echo "Judge Workers:    ${#JUDGE_API_KEYS[@]}"
else
    echo "Judge Workers:    ${#GT_EXTRACT_API_KEYS[@]} (reuse gt workers)"
fi
echo "Repeat Workers:   ${#GT_EXTRACT_API_KEYS[@]} (reuse gt workers)"
echo "=========================================="

run_parallel_gt_extract
run_parallel_gt_proxy

if [ "${SKIP_REPEAT:-0}" = "1" ]; then
    bdi_skip_stage "repeatability" "${RUN_ROOT}/gt_proxy" "${RUN_ROOT}/gt_proxy/repeatability_summary.json"
else
    REPEAT_API_KEYS_EFFECTIVE=("${GT_EXTRACT_API_KEYS[@]}")
    REPEAT_API_KEYS_STR=""
    if [ "${#REPEAT_API_KEYS_EFFECTIVE[@]}" -gt 0 ]; then
        REPEAT_API_KEYS_STR="$(IFS=,; echo "${REPEAT_API_KEYS_EFFECTIVE[*]}")"
    fi
    bdi_run_stage \
        "repeatability" \
        "${RUN_ROOT}/gt_proxy" \
        "${RUN_ROOT}/gt_proxy/repeatability_summary.json" \
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="repeatability" SUMMARY_PATH="${RUN_ROOT}/gt_proxy/repeatability_summary.json" \
            LOG_PATH="${RUN_ROOT}/logs/repeatability.log" STATUS_PATH="${RUN_ROOT}/status/repeatability.json" SPLIT_NAME="$SPLIT_NAME" \
            MODEL_TAG="$REPEAT_MODEL_TAG" REQUEST_INTERVAL="$REPEAT_REQUEST_INTERVAL" REPEAT_K="$REPEAT_K" \
            REPEAT_SAMPLE_SIZE="$REPEAT_SAMPLE_SIZE" CASE_IDS_FILE="$CASE_IDS_FILE" \
            REPEAT_API_KEYS_STR="$REPEAT_API_KEYS_STR" \
            bash "${SCRIPT_DIR}/repeat_extract_gt_bdi.sh"
fi

bdi_render_progress
echo ""
echo "Run complete."
echo "Run root:                 $RUN_ROOT"
echo "GT extract output:        $RUN_ROOT/gt_extract/gt_bdi.jsonl"
echo "GT quality summary:       $RUN_ROOT/gt_proxy/quality_summary.json"
echo "Repeatability summary:    $RUN_ROOT/gt_proxy/repeatability_summary.json"
echo "Run manifest:             $RUN_MANIFEST_PATH"
