#!/bin/bash
# ============================================================================
# Agent BDI 参数 sweep wrapper
#
# 这个脚本不修改 run_agent_proxy.sh，也不覆盖 API key。
# 每个参数组合都直接调用 run_agent_proxy.sh，因此 API key 完全沿用
# run_agent_proxy.sh 当前配置；这里只用环境变量传入提取/验证参数。
#
# 常用：
#   DRY_RUN=1 REPEATS=1 bash bdi_bench/run/run_agent_param_sweep.sh
#   bash bdi_bench/run/run_agent_param_sweep.sh
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$PROJECT_ROOT"

DRY_RUN="${DRY_RUN:-0}"
REPEATS="${REPEATS:-2}"
SWEEP_OUTPUT_DIR="${SWEEP_OUTPUT_DIR:-output/agent_param_sweep}"
RUN_AGENT_PROXY_SCRIPT="${SCRIPT_DIR}/run_agent_proxy.sh"

CONFIGS=(
    "current_strict|6|0.50|8|8|0.70|0.45"
    "more_context|6|0.50|12|10|0.70|0.45"
    "precision_cap|5|0.50|12|10|0.70|0.45"
    "higher_overlap|6|0.55|12|10|0.70|0.45"
    "slightly_more_recall|7|0.50|12|10|0.70|0.45"
    "stricter_supported|6|0.50|12|10|0.75|0.45"
)

next_run_id() {
    python3 - <<'PY'
from bdi_bench.run_state import next_run_id
print(next_run_id("output/runs"))
PY
}

format_run_id() {
    printf "%03d" "$1"
}

write_param_manifest() {
    local run_id="$1"
    local config_name="$2"
    local repeat_idx="$3"
    local max_beliefs="$4"
    local min_overlap="$5"
    local context_top_k="$6"
    local candidate_top_k="$7"
    local support_tau="$8"
    local partial_tau="$9"
    python3 - <<'PY' "$run_id" "$config_name" "$repeat_idx" "$max_beliefs" "$min_overlap" "$context_top_k" "$candidate_top_k" "$support_tau" "$partial_tau"
import json
import sys
from pathlib import Path

run_id, config_name, repeat_idx = sys.argv[1:4]
params = {
    "max_beliefs_per_turn": int(sys.argv[4]),
    "belief_min_overlap": float(sys.argv[5]),
    "evidence_context_top_k": int(sys.argv[6]),
    "candidate_top_k": int(sys.argv[7]),
    "support_tau": float(sys.argv[8]),
    "partial_tau": float(sys.argv[9]),
    "extract_temperature": 0.0,
    "judge_temperature": 0.0,
    "verify_mode": "lexical",
    "link_policy": "strict",
    "support_labels": "supported",
}
run_root = Path("output/runs") / run_id
manifest_path = run_root / "manifest" / "run_manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
manifest["param_sweep"] = True
manifest["param_config_name"] = config_name
manifest["param_repeat"] = int(repeat_idx)
manifest["param_config"] = params
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

sidecar = run_root / "manifest" / "agent_param_config.json"
sidecar.write_text(
    json.dumps(
        {
            "run_id": run_id,
            "config_name": config_name,
            "repeat": int(repeat_idx),
            "params": params,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
PY
}

analyze_sweep_runs() {
    local input_runs="$1"
    local analysis_dir="${SWEEP_OUTPUT_DIR}/analysis"
    mkdir -p "$analysis_dir"
    python3 - <<'PY' "$input_runs" "$analysis_dir"
import csv
import json
import sys
from pathlib import Path
from statistics import mean, pstdev

run_list_path = Path(sys.argv[1])
analysis_dir = Path(sys.argv[2])
runs_root = Path("output/runs")

fields = [
    "schema_valid_rate",
    "parser_success_rate",
    "evidence_link_rate",
    "supported_belief_rate",
    "unsupported_belief_rate",
    "mean_verification_score",
    "kept_belief_mean",
    "low_overlap_drop_rate",
    "mean_external_knowledge_rate",
    "mean_support_rate",
    "mean_atomic_rate",
    "mean_proxy_score",
    "hard_failed_cases",
    "judge_fallback_count",
    "retry_avg_per_turn",
]

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

def read_jsonl(path):
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out

def num(value):
    try:
        return float(value)
    except Exception:
        return 0.0

def case_score(row):
    for key in ("proxy_score", "mean_proxy_score", "score"):
        if key in row:
            return num(row.get(key))
    return num((row.get("metrics") or {}).get("proxy_score"))

def mean_of(rows, key):
    return mean(num(row.get(key)) for row in rows) if rows else 0.0

def std_of(rows, key):
    return pstdev(num(row.get(key)) for row in rows) if len(rows) > 1 else 0.0

def failed_gates(row):
    failures = []
    if row["schema_valid_rate_mean"] != 1.0:
        failures.append("schema_valid_rate!=1.0")
    if row["parser_success_rate_mean"] != 1.0:
        failures.append("parser_success_rate!=1.0")
    if row["hard_failed_cases_mean"] != 0.0:
        failures.append("hard_failed_cases!=0")
    if row["judge_fallback_count_mean"] > 0.0:
        failures.append("judge_fallback_count>0")
    if row["evidence_link_rate_mean"] < 0.93:
        failures.append("evidence_link_rate<0.93")
    if row["unsupported_belief_rate_mean"] > 0.075:
        failures.append("unsupported_belief_rate>0.075")
    if not (4.0 <= row["kept_belief_mean_mean"] <= 6.0):
        failures.append("kept_belief_mean_outside_4_6")
    if row["mean_external_knowledge_rate_mean"] > 0.01:
        failures.append("mean_external_knowledge_rate>0.01")
    return failures

def trust_score(row):
    kept_penalty = abs(row["kept_belief_mean_mean"] - 5.0) / 5.0
    return round(
        0.22 * row["supported_belief_rate_mean"]
        + 0.20 * row["evidence_link_rate_mean"]
        + 0.18 * row["mean_verification_score_mean"]
        + 0.16 * row["mean_support_rate_mean"]
        + 0.12 * row["mean_atomic_rate_mean"]
        - 0.22 * row["unsupported_belief_rate_mean"]
        - 0.08 * row["low_overlap_drop_rate_mean"]
        - 0.06 * kept_penalty,
        6,
    )

run_rows = []
with run_list_path.open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for item in reader:
        run_id = item["run_id"]
        run_root = runs_root / run_id
        proxy = read_json(run_root / "agent_proxy" / "agent_proxy_summary.json")
        semantic = read_json(run_root / "agent_proxy" / "semantic_summary.json")
        manifest = read_json(run_root / "manifest" / "run_manifest.json")
        cases = read_jsonl(run_root / "agent_proxy" / "agent_proxy_case.jsonl")
        combined = {
            "run_id": run_id,
            "config_name": item["config_name"],
            "repeat": int(item["repeat"]),
            "params": manifest.get("param_config") or {},
            "outlier_cases": sorted(
                [
                    {"case_id": str(row.get("case_id") or ""), "proxy_score": round(case_score(row), 6)}
                    for row in cases
                    if str(row.get("case_id") or "")
                ],
                key=lambda row: row["proxy_score"],
            )[:5],
        }
        combined.update(proxy)
        combined.update(semantic)
        run_rows.append(combined)

grouped = {}
for row in run_rows:
    grouped.setdefault(row["config_name"], []).append(row)

configs = []
for name, rows in grouped.items():
    summary = {
        "config_name": name,
        "run_ids": [row["run_id"] for row in rows],
        "run_count": len(rows),
        "params": rows[0].get("params") or {},
    }
    for field in fields:
        summary[f"{field}_mean"] = round(mean_of(rows, field), 6)
        summary[f"{field}_std"] = round(std_of(rows, field), 6)
    summary["failed_gates"] = failed_gates(summary)
    summary["passes_hard_gates"] = not summary["failed_gates"]
    summary["trustworthiness_score"] = trust_score(summary)
    summary["outlier_cases"] = sorted(
        [case for row in rows for case in row.get("outlier_cases", [])],
        key=lambda row: row["proxy_score"],
    )[:5]
    configs.append(summary)

configs.sort(
    key=lambda row: (
        not row["passes_hard_gates"],
        -row["trustworthiness_score"],
        row["unsupported_belief_rate_mean"],
        row["unsupported_belief_rate_std"],
        -row["evidence_link_rate_mean"],
        -row["mean_proxy_score_mean"],
    )
)
for idx, row in enumerate(configs, start=1):
    row["rank"] = idx

payload = {"run_list": str(run_list_path), "configs": configs}
(analysis_dir / "param_sweep_summary.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

csv_rows = []
for row in configs:
    flat = {
        "rank": row["rank"],
        "config_name": row["config_name"],
        "run_ids": ",".join(row["run_ids"]),
        "run_count": row["run_count"],
        "passes_hard_gates": row["passes_hard_gates"],
        "failed_gates": ",".join(row["failed_gates"]),
        "trustworthiness_score": row["trustworthiness_score"],
    }
    for field in fields:
        flat[f"{field}_mean"] = row[f"{field}_mean"]
        flat[f"{field}_std"] = row[f"{field}_std"]
    for key, value in row.get("params", {}).items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            flat[f"param_{key}"] = value
    csv_rows.append(flat)

csv_path = analysis_dir / "param_sweep_summary.csv"
if csv_rows:
    header = []
    for row in csv_rows:
        for key in row:
            if key not in header:
                header.append(key)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(csv_rows)
else:
    csv_path.write_text("", encoding="utf-8")

print(json.dumps({"summary_json": str(analysis_dir / "param_sweep_summary.json"), "summary_csv": str(csv_path)}, ensure_ascii=False))
PY
}

mkdir -p "$SWEEP_OUTPUT_DIR"
run_list_path="${SWEEP_OUTPUT_DIR}/param_sweep_runs.tsv"
if [ "$DRY_RUN" != "1" ]; then
    printf "run_id\tconfig_name\trepeat\n" > "$run_list_path"
fi

dry_base_run_id="$(next_run_id)"
dry_offset=0

for config in "${CONFIGS[@]}"; do
    IFS='|' read -r name max_beliefs min_overlap context_top_k candidate_top_k support_tau partial_tau <<< "$config"
    for repeat_idx in $(seq 1 "$REPEATS"); do
        if [ "$DRY_RUN" = "1" ]; then
            run_id="$(format_run_id $((10#$dry_base_run_id + dry_offset)))"
            dry_offset=$((dry_offset + 1))
        else
            run_id="$(next_run_id)"
        fi

        cmd=(
            env
            RUN_ID="$run_id"
            SPLIT_NAME=pilot
            AGENT_EXTRACT_TEMPERATURE=0.0
            AGENT_JUDGE_TEMPERATURE=0.0
            AGENT_VERIFY_MODE=lexical
            AGENT_LINK_POLICY=strict
            AGENT_SUPPORT_LABELS=supported
            AGENT_MAX_BELIEFS_PER_TURN="$max_beliefs"
            AGENT_BELIEF_MIN_OVERLAP="$min_overlap"
            AGENT_EVIDENCE_CONTEXT_TOP_K="$context_top_k"
            AGENT_CANDIDATE_TOP_K="$candidate_top_k"
            AGENT_SUPPORT_TAU="$support_tau"
            AGENT_PARTIAL_TAU="$partial_tau"
            bash
            "$RUN_AGENT_PROXY_SCRIPT"
        )

        if [ "$DRY_RUN" = "1" ]; then
            echo "DRY RUN config=${name} repeat=${repeat_idx} RUN_ID=${run_id}"
            echo "  Runner: ${RUN_AGENT_PROXY_SCRIPT}"
            echo "  API keys: inherited from run_agent_proxy.sh"
            printf '  '
            printf '%q ' "${cmd[@]}"
            printf '\n'
            continue
        fi

        echo "Running config=${name} repeat=${repeat_idx} run_id=${run_id}"
        "${cmd[@]}" 2>&1 | tee "${SWEEP_OUTPUT_DIR}/${run_id}_${name}_r${repeat_idx}.log"
        write_param_manifest "$run_id" "$name" "$repeat_idx" "$max_beliefs" "$min_overlap" "$context_top_k" "$candidate_top_k" "$support_tau" "$partial_tau"
        printf "%s\t%s\t%s\n" "$run_id" "$name" "$repeat_idx" >> "$run_list_path"
    done
done

if [ "$DRY_RUN" = "1" ]; then
    exit 0
fi

echo "Sweep complete."
echo "Run list: ${run_list_path}"
analyze_sweep_runs "$run_list_path"
