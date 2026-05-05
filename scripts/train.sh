#!/usr/bin/env sh
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# MAC
python main.py \
 --model_name deepseek-chat \
 --stage inital \
 --times 1 \
 --num_doctors 4 \
 --n_round 10

# # MAC with Specialist
# python main_ws.py \
#  --model_name qwen-max-latest \
#  --stage inital \
#  --times 1 \
#  --num_specialists 4 \
#  --n_round 10


#  # MAC without Supervisor
# python main_wo_supr.py \
#  --model_name qwen-max-latest \
#  --stage inital \
#  --times 1 \
#  --num_doctors 4 \
#  --n_round 10
