#!/bin/bash

if [ -n "${BDI_RUN_COMMON_LOADED:-}" ]; then
    return 0
fi
BDI_RUN_COMMON_LOADED=1

bdi_project_root() {
    cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd
}

bdi_init_run_context() {
    local mode="$1"
    local split_name="$2"
    local project_root
    project_root="$(bdi_project_root)"
    local init_json
    init_json="$(python3 -m bdi_bench.run_state init-run \
        --project-root "$project_root" \
        --mode "$mode" \
        --split-name "$split_name" \
        ${RUN_ID:+--run-id "$RUN_ID"})"
    RUN_ID="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['run_id'])" "$init_json")"
    RUN_ROOT="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['run_root'])" "$init_json")"
    RUN_MANIFEST_PATH="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['manifest_path'])" "$init_json")"
    export RUN_ID RUN_ROOT RUN_MANIFEST_PATH
}

bdi_prepare_case_ids() {
    local split_name="$1"
    local output_path="$2"
    if [ -n "${CASE_IDS_FILE:-}" ]; then
        export CASE_IDS_FILE
        return 0
    fi
    local project_root
    project_root="$(bdi_project_root)"
    local split_manifest_path="${SPLIT_MANIFEST_PATH:-${project_root}/configs/bdi/benchmark_split_manifest_v1.json}"
    python3 -m bdi_bench.run_state write-case-ids \
        --split-manifest-path "$split_manifest_path" \
        --split-name "$split_name" \
        --output-path "$output_path" >/dev/null
    CASE_IDS_FILE="$output_path"
    export CASE_IDS_FILE
}

bdi_set_stage_status() {
    local stage_name="$1"
    local status="$2"
    local output_dir="$3"
    local summary_path="$4"
    local log_path="$5"
    local message="${6:-}"
    local status_path="${RUN_ROOT}/status/${stage_name}.json"
    python3 -m bdi_bench.run_state set-stage-status \
        --manifest-path "$RUN_MANIFEST_PATH" \
        --status-path "$status_path" \
        --stage-name "$stage_name" \
        --status "$status" \
        --run-id "$RUN_ID" \
        --output-dir "$output_dir" \
        --summary-path "$summary_path" \
        --log-path "$log_path" \
        ${message:+--message "$message"} >/dev/null
}

bdi_render_progress() {
    if [ -t 1 ]; then
        printf '\033[2J\033[H'
    fi
    python3 -m bdi_bench.run_progress \
        --run-root "$RUN_ROOT" \
        --run-id "$RUN_ID" \
        --mode "$RUN_MODE" \
        --split-name "$SPLIT_NAME" \
        --stage-order "${STAGE_ORDER[@]}"
}

bdi_run_stage() {
    local stage_name="$1"
    local output_dir="$2"
    local summary_path="$3"
    shift 3
    local log_path="${RUN_ROOT}/logs/${stage_name}.log"
    mkdir -p "$output_dir"
    mkdir -p "$(dirname "$summary_path")"
    : > "$log_path"
    bdi_set_stage_status "$stage_name" "RUNNING" "$output_dir" "$summary_path" "$log_path"

    set +e
    "$@" >"$log_path" 2>&1 &
    local pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        bdi_render_progress
        echo ""
        echo "Current log: $log_path"
        sleep "${MONITOR_INTERVAL:-5}"
    done
    wait "$pid"
    local exit_code=$?
    set -e

    if [ "$exit_code" -eq 0 ]; then
        bdi_set_stage_status "$stage_name" "SUCCESS" "$output_dir" "$summary_path" "$log_path"
    else
        bdi_set_stage_status "$stage_name" "FAILED" "$output_dir" "$summary_path" "$log_path"
    fi
    bdi_render_progress
    echo ""
    echo "Stage log: $log_path"
    return "$exit_code"
}

bdi_skip_stage() {
    local stage_name="$1"
    local output_dir="$2"
    local summary_path="$3"
    local log_path="${RUN_ROOT}/logs/${stage_name}.log"
    mkdir -p "$output_dir"
    : > "$log_path"
    bdi_set_stage_status "$stage_name" "SKIPPED" "$output_dir" "$summary_path" "$log_path"
}

bdi_count_case_ids() {
    local case_ids_file="$1"
    wc -l < "$case_ids_file" | tr -d ' '
}

bdi_count_gt_stage_rows() {
    local case_ids_file="$1"
    local project_root
    project_root="$(bdi_project_root)"
    local bdi_cases_path="${project_root}/data/bdi_cases.jsonl"
    python3 - <<'PY' "$bdi_cases_path" "$case_ids_file"
import sys
from pathlib import Path

from bdi_bench.gt_bdi_extractor import count_selected_gt_rows

bdi_cases_path = sys.argv[1]
case_ids_file = sys.argv[2]
case_ids = None
if case_ids_file and Path(case_ids_file).exists():
    case_ids = [line.strip() for line in Path(case_ids_file).read_text(encoding="utf-8").splitlines() if line.strip()]
print(count_selected_gt_rows(bdi_cases_path, case_ids=case_ids))
PY
}

bdi_merge_stage_results() {
    local merge_type="$1"
    local batch_root="$2"
    local output_path="$3"
    BATCH_ROOT="$batch_root" OUTPUT="$output_path" bash "$(dirname "${BASH_SOURCE[0]}")/merge_results.sh" "$merge_type" >/dev/null
}

bdi_write_json_summary() {
    local output_path="$1"
    local json_payload="$2"
    python3 - <<'PY' "$output_path" "$json_payload"
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(sys.argv[2])
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
PY
}
