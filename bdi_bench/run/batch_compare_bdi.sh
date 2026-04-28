#!/bin/bash
# ============================================================================
# batch_compare_bdi.sh - 分批对比 GT BDI 与 Agent BDI（多 API key 并行）
#
# 功能：
#   将对比任务分成 N 批，每批用不同 API key 并行运行 3 层匹配对比。
#   L3 判定需要 LLM 调用，所以需要 API key。
#
# 前置条件：
#   output/gt_bdi/gt_bdi.jsonl（已合并的 GT BDI）
#   output/agent_traces_llm/bdi_agent_traces_from_output.jsonl（已合并的 Agent BDI）
#
# 输出：
#   output/gt_bdi/compare_runs/001/batch_1/comparison.jsonl
#   output/gt_bdi/compare_runs/001/batch_2/comparison.jsonl
#   ...
#   合并后: output/gt_bdi/comparison.jsonl
#
# 用法：
#   bash bdi_bench/run/batch_compare_bdi.sh              # 自动创建下一个运行目录，如 001/002
#   bash bdi_bench/run/batch_compare_bdi.sh 1            # 只启动第 1 批
#   RUN_ID=003 bash bdi_bench/run/batch_compare_bdi.sh   # 指定运行编号
#
# 完成后合并：
#   BATCH_ROOT=output/gt_bdi/compare_runs/001 bash bdi_bench/run/merge_results.sh comparison
# ============================================================================

set -e

# ======================================================================
# ★ 配置区 - 根据你的 API key 数量修改这里 ★
# ======================================================================

API_KEYS=(
    zhongzhuan-deepseek-v3.2-001
    zhongzhuan-deepseek-v3.2-002
    zhongzhuan-deepseek-v3.2-003
    # zhongzhuan-deepseek-v3.2-004
    # zhongzhuan-deepseek-v3.2-005
)

# Agent traces 总 case 数（和合并后的 agent_traces 行数一致）
AGENT_TOTAL=302

# 对比参数
L2_THRESHOLD="${L2_THRESHOLD:-0.6}"
L3_RANGE_LOW="${L3_RANGE_LOW:-0.3}"
L3_RANGE_HIGH="${L3_RANGE_HIGH:-0.7}"
TEMPERATURE="${TEMPERATURE:-0.0}"
REQUEST_INTERVAL="${REQUEST_INTERVAL:-5}"
PROGRESS_INTERVAL="${PROGRESS_INTERVAL:-5}"

# ======================================================================
# ★ 配置区结束 ★
# ======================================================================

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$PROJECT_ROOT"

NUM_BATCHES=${#API_KEYS[@]}
BATCH_SIZE=$(( (AGENT_TOTAL + NUM_BATCHES - 1) / NUM_BATCHES ))

GT_BDI_PATH="${PROJECT_ROOT}/output/gt_bdi/gt_bdi.jsonl"
AGENT_TRACES_PATH="${PROJECT_ROOT}/output/agent_traces_llm/bdi_agent_traces_from_output.jsonl"
CONFIG_LIST_PATH="${PROJECT_ROOT}/configs/config_list.json"

RUN_BATCH="${1:-}"
RUNS_ROOT="${PROJECT_ROOT}/output/gt_bdi/compare_runs"
RUN_ID="${RUN_ID:-}"

PIDS=()
BATCH_IDS=()
BATCH_OUTPUTS=()
BATCH_LOGS=()
BATCH_EXPECTED=()
BATCH_STATUS=()
BATCH_FINAL_SUMMARY=()
COMPLETED_BATCHES=0
FAILED_BATCHES=0
LOCK_FILE="${PROJECT_ROOT}/output/gt_bdi/batch_compare_bdi.lock"

next_run_id() {
    local max_id=0
    local path=""
    local name=""
    local number=0

    mkdir -p "$RUNS_ROOT"
    for path in "$RUNS_ROOT"/[0-9][0-9][0-9]; do
        if [ ! -d "$path" ]; then
            continue
        fi
        name="$(basename "$path")"
        number=$((10#$name))
        if [ "$number" -gt "$max_id" ]; then
            max_id="$number"
        fi
    done

    printf "%03d" $((max_id + 1))
}

normalize_run_id() {
    local value="$1"
    if [[ ! "$value" =~ ^[0-9]+$ ]]; then
        echo "RUN_ID 必须是数字，例如 001 或 12" >&2
        exit 1
    fi
    printf "%03d" "$((10#$value))"
}

progress_bar() {
    local current="$1"
    local total="$2"
    local width="${3:-30}"
    local filled=0
    local empty=0
    local percent=0

    if [ "$total" -gt 0 ]; then
        filled=$(( current * width / total ))
        percent=$(( current * 100 / total ))
    fi
    empty=$(( width - filled ))

    printf "["
    printf "%${filled}s" "" | tr " " "#"
    printf "%${empty}s" "" | tr " " "-"
    printf "] %3d%%" "$percent"
}

count_jsonl_rows() {
    local path="$1"
    if [ -f "$path" ]; then
        wc -l < "$path" | tr -d " "
    else
        printf "0"
    fi
}

latest_tqdm_progress() {
    local log_path="$1"
    if [ ! -f "$log_path" ]; then
        printf "-"
        return
    fi

    python3 - "$log_path" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(errors="ignore")
matches = re.findall(r"(\d+)%\|.*?\|\s*([0-9]+)/([0-9]+)", text)
if not matches:
    print("-")
else:
    percent, done, total = matches[-1]
    print(f"{done}/{total} ({percent}%)")
PY
}

latest_tqdm_counts() {
    local log_path="$1"
    if [ ! -f "$log_path" ]; then
        printf "0 0"
        return
    fi

    python3 - "$log_path" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(errors="ignore")
matches = re.findall(r"(\d+)%\|.*?\|\s*([0-9]+)/([0-9]+)", text)
if not matches:
    print("0 0")
else:
    _, done, total = matches[-1]
    print(f"{done} {total}")
PY
}

extract_summary_line() {
    local log_path="$1"
    python3 - "$log_path" <<'PY'
import json
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(errors="ignore")
decoder = json.JSONDecoder()
best = None
for idx, ch in enumerate(text):
    if ch != "{":
        continue
    try:
        obj, _ = decoder.raw_decode(text[idx:])
    except json.JSONDecodeError:
        continue
    if isinstance(obj, dict) and {"total_cases", "avg_BC", "avg_BD"}.issubset(obj):
        best = obj

if not best:
    print("summary=missing")
else:
    print(
        "cases={total_cases} l3_calls={total_l3_calls} avg_BC={avg_BC} avg_BD={avg_BD}".format(
            total_cases=best.get("total_cases", 0),
            total_l3_calls=best.get("total_l3_calls", 0),
            avg_BC=best.get("avg_BC", 0),
            avg_BD=best.get("avg_BD", 0),
        )
    )
PY
}

is_pid_running() {
    local target_pid="$1"
    local running_pid=""
    for running_pid in $(jobs -pr); do
        if [ "$running_pid" = "$target_pid" ]; then
            return 0
        fi
    done
    return 1
}

cleanup() {
    local exit_code=$?
    local pid=""

    if [ "$exit_code" -ne 0 ]; then
        for pid in "${PIDS[@]}"; do
            if is_pid_running "$pid"; then
                kill "$pid" 2>/dev/null || true
            fi
        done
    fi

    if [ -f "$LOCK_FILE" ] && [ "$(cat "$LOCK_FILE" 2>/dev/null)" = "$$" ]; then
        rm -f "$LOCK_FILE"
    fi
}

print_status_table() {
    local active_total="${#PIDS[@]}"
    local i=0
    local batch_id=""
    local output_path=""
    local log_path=""
    local rows=0
    local expected=0
    local status=""
    local tqdm_progress=""
    local counts=""
    local done_cases=0
    local total_cases=0
    local current_done=0
    local current_total=0

    echo ""
    for i in "${!PIDS[@]}"; do
        status="${BATCH_STATUS[$i]}"
        expected="${BATCH_EXPECTED[$i]}"
        counts="$(latest_tqdm_counts "${BATCH_LOGS[$i]}")"
        current_done="${counts%% *}"
        current_total="${counts##* }"
        if [ "$status" = "success" ]; then
            current_done="$expected"
            current_total="$expected"
        elif [ "$current_total" -eq 0 ]; then
            current_total="$expected"
        fi
        done_cases=$((done_cases + current_done))
        total_cases=$((total_cases + current_total))
    done

    echo "总体进度: $(progress_bar "$done_cases" "$total_cases")  ${done_cases}/${total_cases} cases，${COMPLETED_BATCHES}/${active_total} 批完成，失败 ${FAILED_BATCHES}"
    printf "%-8s %-10s %-14s %-14s %s\n" "批次" "状态" "输出文件行数" "case进度" "日志"
    for i in "${!PIDS[@]}"; do
        batch_id="${BATCH_IDS[$i]}"
        output_path="${BATCH_OUTPUTS[$i]}"
        log_path="${BATCH_LOGS[$i]}"
        expected="${BATCH_EXPECTED[$i]}"
        status="${BATCH_STATUS[$i]}"
        rows="$(count_jsonl_rows "$output_path")"
        tqdm_progress="$(latest_tqdm_progress "$log_path")"
        printf "%-8s %-10s %-14s %-14s %s\n" "batch_$batch_id" "$status" "$rows/$expected" "$tqdm_progress" "$log_path"
    done
}

mark_finished_batches() {
    local i=0
    local pid=""
    local batch_id=""
    local status=""
    local exit_code=0
    local summary_line=""

    for i in "${!PIDS[@]}"; do
        status="${BATCH_STATUS[$i]}"
        if [ "$status" != "running" ]; then
            continue
        fi

        pid="${PIDS[$i]}"
        batch_id="${BATCH_IDS[$i]}"
        if is_pid_running "$pid"; then
            continue
        fi

        if wait "$pid"; then
            exit_code=0
        else
            exit_code=$?
        fi

        summary_line="$(extract_summary_line "${BATCH_LOGS[$i]}")"
        BATCH_FINAL_SUMMARY[$i]="$summary_line"
        COMPLETED_BATCHES=$((COMPLETED_BATCHES + 1))

        if [ "$exit_code" -eq 0 ]; then
            BATCH_STATUS[$i]="success"
            echo ""
            echo "[OK] batch_${batch_id} 成功: $summary_line"
        else
            BATCH_STATUS[$i]="failed"
            FAILED_BATCHES=$((FAILED_BATCHES + 1))
            echo ""
            echo "[FAIL] batch_${batch_id} 失败: exit_code=${exit_code}, $summary_line"
            echo "   查看日志: ${BATCH_LOGS[$i]}"
        fi
    done
}

echo "=========================================="
echo "分批对比 BDI"
echo "=========================================="
echo "API Key 数量:   $NUM_BATCHES"
echo "总 Cases:       $AGENT_TOTAL"
echo "每批 Cases:     $BATCH_SIZE"
echo "L2 Threshold:   $L2_THRESHOLD"
echo "L3 Range:       [$L3_RANGE_LOW, $L3_RANGE_HIGH)"
echo "Request Interval: ${REQUEST_INTERVAL}s"
echo "Progress Interval: ${PROGRESS_INTERVAL}s"
echo "=========================================="

mkdir -p "$(dirname "$LOCK_FILE")"
if [ -n "$RUN_BATCH" ]; then
    if [[ ! "$RUN_BATCH" =~ ^[0-9]+$ ]] || [ "$RUN_BATCH" -lt 1 ] || [ "$RUN_BATCH" -gt "$NUM_BATCHES" ]; then
        echo "批次号无效: ${RUN_BATCH}，可用范围是 1-${NUM_BATCHES}"
        exit 1
    fi
fi

if [ -z "$RUN_ID" ]; then
    RUN_ID="$(next_run_id)"
else
    RUN_ID="$(normalize_run_id "$RUN_ID")"
fi
RUN_DIR="${RUNS_ROOT}/${RUN_ID}"
if [ -e "$RUN_DIR" ]; then
    echo "运行目录已存在: $RUN_DIR"
    echo "请换一个 RUN_ID，或不指定 RUN_ID 让脚本自动创建下一个编号。"
    exit 1
fi

if [ -f "$LOCK_FILE" ]; then
    OLD_PID="$(cat "$LOCK_FILE" 2>/dev/null || true)"
    if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
        echo "已有 batch_compare_bdi.sh 在运行，PID: $OLD_PID"
        echo "如果确认它已经不需要了，请先停止该进程，再重新运行。"
        exit 1
    fi
    rm -f "$LOCK_FILE"
fi
echo "$$" > "$LOCK_FILE"
trap cleanup EXIT
trap 'echo ""; echo "收到中断信号，正在停止本次启动的子进程..."; exit 130' INT
trap 'echo ""; echo "收到终止信号，正在停止本次启动的子进程..."; exit 143' TERM

mkdir -p "$RUN_DIR"
echo "运行编号:       $RUN_ID"
echo "运行目录:       $RUN_DIR"

for i in $(seq 1 $NUM_BATCHES); do
    if [ -n "$RUN_BATCH" ] && [ "$RUN_BATCH" != "$i" ]; then
        continue
    fi

    BATCH_START=$(( (i - 1) * BATCH_SIZE ))
    if [ "$i" -eq "$NUM_BATCHES" ]; then
        THIS_BATCH_SIZE=0
        EXPECTED_CASES=$(( AGENT_TOTAL - BATCH_START ))
    else
        THIS_BATCH_SIZE=$BATCH_SIZE
        EXPECTED_CASES=$THIS_BATCH_SIZE
    fi

    TAG="${API_KEYS[$((i-1))]}"
    BATCH_DIR="${RUN_DIR}/batch_${i}"
    BATCH_OUTPUT="${BATCH_DIR}/comparison.jsonl"
    BATCH_LOG="${BATCH_DIR}/comparison.log"

    mkdir -p "$BATCH_DIR"
    : > "$BATCH_LOG"
    rm -f "$BATCH_OUTPUT"

    echo ""
    echo "--- 批次 $i/$NUM_BATCHES ---"
    echo "  Batch Start:  $BATCH_START"
    echo "  Batch Size:   ${THIS_BATCH_SIZE:-全部剩余}"
    echo "  Model Tag:    $TAG"
    echo "  Output:       $BATCH_OUTPUT"
    echo "  Log:          $BATCH_LOG"

    python3 -c "
import json
import sys
sys.path.insert(0, '.')

from bdi_bench.bdi_comparator import run_bdi_comparison

summary = run_bdi_comparison(
    gt_bdi_path='${GT_BDI_PATH}',
    agent_traces_path='${AGENT_TRACES_PATH}',
    output_path='${BATCH_OUTPUT}',
    config_list_path='${CONFIG_LIST_PATH}',
    model_tag='${TAG}',
    temperature=${TEMPERATURE},
    l2_threshold=${L2_THRESHOLD},
    l3_range_low=${L3_RANGE_LOW},
    l3_range_high=${L3_RANGE_HIGH},
    request_interval_sec=${REQUEST_INTERVAL},
    batch_start=${BATCH_START},
    batch_size=${THIS_BATCH_SIZE},
)

print(json.dumps(summary, indent=2, ensure_ascii=False))
" > "$BATCH_LOG" 2>&1 &

    PIDS+=("$!")
    BATCH_IDS+=("$i")
    BATCH_OUTPUTS+=("$BATCH_OUTPUT")
    BATCH_LOGS+=("$BATCH_LOG")
    BATCH_EXPECTED+=("$EXPECTED_CASES")
    BATCH_STATUS+=("running")
    BATCH_FINAL_SUMMARY+=("")

done

if [ "${#PIDS[@]}" -eq 0 ]; then
    echo "没有启动任何批次，请检查参数: ${RUN_BATCH}"
    exit 1
fi

print_status_table
while [ "$COMPLETED_BATCHES" -lt "${#PIDS[@]}" ]; do
    sleep "$PROGRESS_INTERVAL"
    mark_finished_batches
    print_status_table
done

echo ""
echo "=========================================="
if [ "$FAILED_BATCHES" -eq 0 ]; then
    echo "所有对比批次完成，全部成功！"
else
    echo "所有对比批次已结束，失败批次数: $FAILED_BATCHES"
fi
echo ""
echo "批次结果："
for i in "${!PIDS[@]}"; do
    echo "  batch_${BATCH_IDS[$i]}: ${BATCH_STATUS[$i]} | ${BATCH_FINAL_SUMMARY[$i]} | log=${BATCH_LOGS[$i]}"
done
echo ""
echo "下一步：合并"
echo "  BATCH_ROOT=${RUN_DIR} bash bdi_bench/run/merge_results.sh comparison"
echo "=========================================="

if [ "$FAILED_BATCHES" -gt 0 ]; then
    exit 1
fi
