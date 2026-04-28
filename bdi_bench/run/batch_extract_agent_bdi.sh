#!/bin/bash
# ============================================================================
# batch_extract_agent_bdi.sh - 分批提取 Agent BDI（多 API key 并行）
#
# 功能：
#   将 302 个 case 分成 N 批，每批用不同 API key 并行提取 Agent BDI。
#   每个批次输出到独立目录，完成后用 merge_results.sh 合并。
#
# 前置条件：
#   在 configs/config_list.json 中添加多个 API key 条目，例如：
#     {"model": "deepseek-chat", "api_key": "sk-aaa...", "base_url": "https://openrouter.fans/v1", "tags": ["zhongzhuan-deepseek-v3.2-001"]}
#     {"model": "deepseek-chat", "api_key": "sk-bbb...", "base_url": "https://openrouter.fans/v1", "tags": ["zhongzhuan-deepseek-v3.2-002"]}
#     {"model": "deepseek-chat", "api_key": "sk-ccc...", "base_url": "https://openrouter.fans/v1", "tags": ["zhongzhuan-deepseek-v3.2-00N"]}
#
# 输入：
#   output/MAC/inital/deepseek-chat/4-10/1/（原始对话日志）
#
# 输出：
#   output/agent_traces_llm/batch_1/bdi_agent_traces_from_output.jsonl
#   output/agent_traces_llm/batch_2/bdi_agent_traces_from_output.jsonl
#   output/agent_traces_llm/batch_3/bdi_agent_traces_from_output.jsonl
#
# 用法：
#   bash bdi_bench/run/batch_extract_agent_bdi.sh          # 启动所有批次
#   bash bdi_bench/run/batch_extract_agent_bdi.sh 1        # 只启动第 1 批
#   bash bdi_bench/run/batch_extract_agent_bdi.sh 2        # 只启动第 2 批
#
# 完成后合并：
#   BATCH_ROOT=output/agent_traces_llm_runs/<RUN_NAME> bash bdi_bench/run/merge_results.sh agent_bdi
#
# 运行时输出：
#   - 每个 batch 会写入独立 log
#   - batch 完成后会打印成功/失败、各阶段 JSONL 条数、以及前几个提取出的 belief/desire 预览
# ============================================================================

set -e
set -o pipefail

# ======================================================================
# ★ 配置区 - 根据你的 API key 数量修改这里 ★
# ======================================================================

# API key 配置列表（对应 configs/config_list.json 中的 tags）
API_KEYS=(
    "zhongzhuan-deepseek-v3.2-001"
    "zhongzhuan-deepseek-v3.2-002"
)

# Agent BDI 总 case 数（即 *_conversation.json 文件数量）
# 如果不确定，运行: ls output/MAC/inital/deepseek-chat/4-10/1/*_conversation.json | wc -l
TOTAL_CASES=302

# 以下参数通常不需要改
INPUT_DIR="${INPUT_DIR:-output/MAC/inital/deepseek-chat/4-10/1}"
EXTRACT_MODE="${EXTRACT_MODE:-llm}"
VERIFY_MODE="${VERIFY_MODE:-lexical}"
REQUEST_INTERVAL="${REQUEST_INTERVAL:-1}"
MAX_RETRIES="${MAX_RETRIES:-5}"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-5}"

# ======================================================================
# ★ 配置区结束 ★
# ======================================================================

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$PROJECT_ROOT"

RUN_NAME="${RUN_NAME:-$(date +%Y%m%d_%H%M%S)}"
RUN_OUTPUT_ROOT="${PROJECT_ROOT}/output/agent_traces_llm_runs/${RUN_NAME}"
LOG_ROOT="${RUN_OUTPUT_ROOT}/_batch_logs"
MONITOR_ROWS="${LOG_ROOT}/monitor_batches.tsv"
mkdir -p "$LOG_ROOT"
: > "$MONITOR_ROWS"

NUM_BATCHES=${#API_KEYS[@]}
BATCH_SIZE=$(( (TOTAL_CASES + NUM_BATCHES - 1) / NUM_BATCHES ))

RUN_BATCH="${1:-}"

print_batch_summary() {
    local batch_id="$1"
    local tag="$2"
    local exit_code="$3"
    local batch_dir="${RUN_OUTPUT_ROOT}/batch_${batch_id}"
    local log_path="${LOG_ROOT}/batch_${batch_id}.log"
    local status="SUCCESS"

    if [ "$exit_code" -ne 0 ]; then
        status="FAILED"
    fi

    echo ""
    echo "===== Batch ${batch_id} Summary (${status}) ====="
    echo "Model Tag: $tag"
    echo "Log:       $log_path"

    if [ -f "${batch_dir}/bdi_raw_traces_from_output.jsonl" ]; then
        echo "Raw turns:      $(wc -l < "${batch_dir}/bdi_raw_traces_from_output.jsonl" | tr -d ' ')"
    fi
    if [ -f "${batch_dir}/bdi_extracted_from_output.jsonl" ]; then
        echo "Extracted rows: $(wc -l < "${batch_dir}/bdi_extracted_from_output.jsonl" | tr -d ' ')"
    fi
    if [ -f "${batch_dir}/bdi_verified_from_output.jsonl" ]; then
        echo "Verified rows:  $(wc -l < "${batch_dir}/bdi_verified_from_output.jsonl" | tr -d ' ')"
    fi
    if [ -f "${batch_dir}/bdi_agent_traces_from_output.jsonl" ]; then
        echo "Final traces:   $(wc -l < "${batch_dir}/bdi_agent_traces_from_output.jsonl" | tr -d ' ')"
    fi

    if [ -f "${batch_dir}/bdi_agent_traces_from_output.jsonl" ]; then
        python - "$batch_dir/bdi_agent_traces_from_output.jsonl" <<'PY'
import json
import sys

path = sys.argv[1]
try:
    with open(path, "r", encoding="utf-8") as f:
        first = json.loads(next(f))
except Exception:
    sys.exit(0)

turns = first.get("turns") or []
beliefs = []
desires = []
for turn in turns:
    state = turn.get("bdi_state") or {}
    for item in state.get("beliefs_supported") or []:
        text = str(item.get("text") or "").strip()
        if text and text not in beliefs:
            beliefs.append(text)
    for item in state.get("desires") or []:
        text = str(item.get("text") or "").strip()
        if text and text not in desires:
            desires.append(text)

print("Preview case_id: {}".format(first.get("case_id") or ""))
if beliefs:
    print("Belief preview:")
    for text in beliefs[:3]:
        print("  - {}".format(text[:180]))
if desires:
    print("Desire preview:")
    for text in desires[:2]:
        print("  - {}".format(text[:180]))
PY
    fi

    if [ "$exit_code" -ne 0 ] && [ -f "$log_path" ]; then
        echo "Last log lines:"
        tail -n 20 "$log_path"
    fi
}

render_progress_panel() {
    if [ ! -f "$MONITOR_ROWS" ]; then
        return
    fi
    if [ -t 1 ]; then
        printf '\033[2J\033[H'
    fi
    python -m bdi_bench.batch_progress \
        --run-name "$RUN_NAME" \
        --monitor-rows "$MONITOR_ROWS"
    echo ""
    echo "Refresh every ${MONITOR_INTERVAL}s. Detailed logs remain in: $LOG_ROOT"
}

echo "=========================================="
echo "分批提取 Agent BDI"
echo "=========================================="
echo "API Key 数量:   $NUM_BATCHES"
echo "总 Cases:       $TOTAL_CASES"
echo "每批 Cases:     $BATCH_SIZE"
echo "Request Interval: ${REQUEST_INTERVAL}s"
echo "Monitor Interval: ${MONITOR_INTERVAL}s"
echo "Run Name:       $RUN_NAME"
echo "Output Root:    $RUN_OUTPUT_ROOT"
echo "Logs:           $LOG_ROOT"
echo "=========================================="

PIDS=()
PID_BATCH_IDS=()
PID_TAGS=()
PID_STATUS_PATHS=()
PID_EXIT_CODES=()

for i in $(seq 1 $NUM_BATCHES); do
    if [ -n "$RUN_BATCH" ] && [ "$RUN_BATCH" != "$i" ]; then
        continue
    fi

    BATCH_START=$(( (i - 1) * BATCH_SIZE ))
    # 最后一批取剩余全部
    if [ "$i" -eq "$NUM_BATCHES" ]; then
        THIS_MAX_CASES=0
    else
        THIS_MAX_CASES=$BATCH_SIZE
    fi

    TAG="${API_KEYS[$((i-1))]}"
    STATUS_PATH="${LOG_ROOT}/batch_${i}.status"
    LOG_PATH="${LOG_ROOT}/batch_${i}.log"
    printf 'PENDING\n' > "$STATUS_PATH"
    printf "%s\t%s\t%s\t%s\n" "$i" "$TAG" "$LOG_PATH" "$STATUS_PATH" >> "$MONITOR_ROWS"

    echo ""
    echo "--- 批次 $i/$NUM_BATCHES ---"
    echo "  Batch Start:  $BATCH_START"
    echo "  Max Cases:    ${THIS_MAX_CASES:-全部剩余}"
    echo "  Model Tag:    $TAG"
    echo "  Log File:     ${LOG_ROOT}/batch_${i}.log"

    if [ -n "$RUN_BATCH" ]; then
        set +e
        printf 'RUNNING\n' > "$STATUS_PATH"
        BATCH_ID=$i \
        BATCH_START=$BATCH_START \
        MAX_CASES=$THIS_MAX_CASES \
        MODEL_TAG=$TAG \
        OUTPUT_ROOT=$RUN_OUTPUT_ROOT \
        INPUT_DIR=$INPUT_DIR \
        EXTRACT_MODE=$EXTRACT_MODE \
        VERIFY_MODE=$VERIFY_MODE \
        REQUEST_INTERVAL=$REQUEST_INTERVAL \
        MAX_RETRIES=$MAX_RETRIES \
        bash bdi_bench/run/extract_agent_bdi.sh 2>&1 | tee "$LOG_PATH"
        exit_code=${PIPESTATUS[0]}
        set -e
        if [ "$exit_code" -eq 0 ]; then
            printf 'SUCCESS\n' > "$STATUS_PATH"
        else
            printf 'FAILED\n' > "$STATUS_PATH"
        fi
        print_batch_summary "$i" "$TAG" "$exit_code"
        if [ "$exit_code" -ne 0 ]; then
            exit "$exit_code"
        fi
    else
        printf 'RUNNING\n' > "$STATUS_PATH"
        BATCH_ID=$i \
        BATCH_START=$BATCH_START \
        MAX_CASES=$THIS_MAX_CASES \
        MODEL_TAG=$TAG \
        OUTPUT_ROOT=$RUN_OUTPUT_ROOT \
        INPUT_DIR=$INPUT_DIR \
        EXTRACT_MODE=$EXTRACT_MODE \
        VERIFY_MODE=$VERIFY_MODE \
        REQUEST_INTERVAL=$REQUEST_INTERVAL \
        MAX_RETRIES=$MAX_RETRIES \
        bash bdi_bench/run/extract_agent_bdi.sh > "$LOG_PATH" 2>&1 &
        PIDS+=("$!")
        PID_BATCH_IDS+=("$i")
        PID_TAGS+=("$TAG")
        PID_STATUS_PATHS+=("$STATUS_PATH")
        PID_EXIT_CODES+=("")
    fi

done

if [ -z "$RUN_BATCH" ]; then
    remaining=${#PIDS[@]}
    render_progress_panel
    while [ "$remaining" -gt 0 ]; do
        remaining=0
        for idx in "${!PIDS[@]}"; do
            pid="${PIDS[$idx]}"
            status_path="${PID_STATUS_PATHS[$idx]}"
            current_status="$(cat "$status_path" 2>/dev/null || echo PENDING)"
            if [ "$current_status" = "RUNNING" ] || [ "$current_status" = "PENDING" ]; then
                if kill -0 "$pid" 2>/dev/null; then
                    remaining=$((remaining + 1))
                else
                    if wait "$pid"; then
                        exit_code=0
                        printf 'SUCCESS\n' > "$status_path"
                    else
                        exit_code=$?
                        printf 'FAILED\n' > "$status_path"
                    fi
                    PID_EXIT_CODES[$idx]="$exit_code"
                fi
            fi
        done
        render_progress_panel
        if [ "$remaining" -gt 0 ]; then
            sleep "$MONITOR_INTERVAL"
        fi
    done

    overall_exit=0
    for idx in "${!PIDS[@]}"; do
        batch_id="${PID_BATCH_IDS[$idx]}"
        tag="${PID_TAGS[$idx]}"
        exit_code="${PID_EXIT_CODES[$idx]:-0}"
        print_batch_summary "$batch_id" "$tag" "$exit_code"
        if [ "$exit_code" -ne 0 ]; then
            overall_exit="$exit_code"
        fi
    done
    if [ "$overall_exit" -ne 0 ]; then
        exit "$overall_exit"
    fi
fi

echo ""
echo "=========================================="
echo "所有批次完成！"
echo ""
echo "下一步：合并批次文件"
echo "  BATCH_ROOT=${RUN_OUTPUT_ROOT#$PROJECT_ROOT/} bash bdi_bench/run/merge_results.sh agent_bdi"
echo "=========================================="
