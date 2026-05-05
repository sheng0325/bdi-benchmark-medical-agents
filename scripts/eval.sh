#!/usr/bin/env sh
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# 以后修改配置修改这些即可
MODEL_NAME="deepseek-chat"
DATASET_NAME="rare_disease_302"
STAGE="inital"
NUM_DOCTORS=4
N_ROUND=10
TIMES=1
OUTPUT_DIR="output/MAC/${STAGE}/${MODEL_NAME}/${NUM_DOCTORS}-${N_ROUND}/${TIMES}"

python evaluate.py \
    --model_name "$MODEL_NAME" \
    --dataset_name "$DATASET_NAME" \
    --stage "$STAGE" \
    --output_dir "$OUTPUT_DIR"
