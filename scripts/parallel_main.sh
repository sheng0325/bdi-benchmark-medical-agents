#!/bin/bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CONFIG="${CONFIG:-configs/config_list.json}"
DATASET_NAME="${DATASET_NAME:-rare_disease_302}"
STAGE="${STAGE:-inital}"
TIMES="${TIMES:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-output}"
NUM_DOCTORS="${NUM_DOCTORS:-3}"
N_ROUND="${N_ROUND:-13}"

if [ -n "${MODEL_TAGS:-}" ]; then
    read -r -a API_KEYS <<< "${MODEL_TAGS}"
else
    API_KEYS=(
        "siliconflow-deepseek-v3.2-001"
        "siliconflow-deepseek-v3.2-002"
        "siliconflow-deepseek-v3.2-003"
        "siliconflow-deepseek-v3.2-004"
        "siliconflow-deepseek-v3.2-005"
    )
fi

if [ "${#API_KEYS[@]}" -eq 0 ]; then
    echo "MODEL_TAGS/API_KEYS is empty" >&2
    exit 1
fi

default_output_model_name() {
    local first_tag="$1"
    if [[ "$first_tag" =~ ^(.+)-[0-9]{3}$ ]]; then
        echo "${BASH_REMATCH[1]}"
    else
        echo "$first_tag"
    fi
}

OUTPUT_MODEL_NAME="${OUTPUT_MODEL_NAME:-$(default_output_model_name "${API_KEYS[0]}")}"
DATASET_PATH="dataset/${DATASET_NAME}.json"
LOG_DIR="${OUTPUT_DIR}/parallel_main_logs/${STAGE}/${TIMES}"

TOTAL_CASES="$("$PYTHON_BIN" - <<'PY' "$DATASET_PATH"
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    payload = json.load(f)

print(len(payload["Cases"]))
PY
)"

WORKER_COUNT="${#API_KEYS[@]}"
BATCH_SIZE=$(( (TOTAL_CASES + WORKER_COUNT - 1) / WORKER_COUNT ))

mkdir -p "$LOG_DIR"

echo "=========================================="
echo "Parallel main.py runner"
echo "=========================================="
echo "Workers:           $WORKER_COUNT"
echo "Dataset:           $DATASET_NAME ($TOTAL_CASES cases)"
echo "Stage:             $STAGE"
echo "Times:             $TIMES"
echo "Output dir:        $OUTPUT_DIR"
echo "Output model:      $OUTPUT_MODEL_NAME"
echo "Num doctors:       $NUM_DOCTORS"
echo "N round:           $N_ROUND"
echo "Batch size:        $BATCH_SIZE"
echo "Extra args:        $*"
echo "=========================================="

pids=()
labels=()

for i in "${!API_KEYS[@]}"; do
    worker_id=$((i + 1))
    tag="${API_KEYS[$i]}"
    case_start=$(( i * BATCH_SIZE ))
    case_end=$(( case_start + BATCH_SIZE ))
    if [ "$case_end" -gt "$TOTAL_CASES" ]; then
        case_end="$TOTAL_CASES"
    fi

    if [ "$case_start" -ge "$TOTAL_CASES" ]; then
        echo "Skip worker ${worker_id}: empty slice for tag=${tag}"
        continue
    fi

    log_path="${LOG_DIR}/batch_${worker_id}.log"

    echo "Launch worker ${worker_id}: tag=${tag}, range=[${case_start}, ${case_end})"

    "$PYTHON_BIN" main.py \
        --config "$CONFIG" \
        --model_name "$tag" \
        --output_model_name "$OUTPUT_MODEL_NAME" \
        --dataset_name "$DATASET_NAME" \
        --stage "$STAGE" \
        --times "$TIMES" \
        --output_dir "$OUTPUT_DIR" \
        --num_doctors "$NUM_DOCTORS" \
        --n_round "$N_ROUND" \
        --case_start "$case_start" \
        --case_end "$case_end" \
        "$@" >"$log_path" 2>&1 &

    pids+=("$!")
    labels+=("worker ${worker_id} (${tag})")
done

if [ "${#pids[@]}" -eq 0 ]; then
    echo "No workers launched" >&2
    exit 1
fi

failures=0

for i in "${!pids[@]}"; do
    pid="${pids[$i]}"
    label="${labels[$i]}"
    if wait "$pid"; then
        echo "${label} finished successfully"
    else
        echo "${label} failed" >&2
        failures=$((failures + 1))
    fi
done

if [ "$failures" -ne 0 ]; then
    echo "${failures} worker(s) failed. Check logs under ${LOG_DIR}" >&2
    exit 1
fi

echo "All workers finished. Results are under ${OUTPUT_DIR}/MAC/${STAGE}/${OUTPUT_MODEL_NAME}/${NUM_DOCTORS}-${N_ROUND}/${TIMES}"
