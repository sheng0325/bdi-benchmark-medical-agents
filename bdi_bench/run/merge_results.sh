#!/bin/bash
# ============================================================================
# merge_results.sh - 通用合并脚本（按 _original_index 排序，保持原始顺序）
#
# 功能：
#   将分批产出的 JSONL 文件合并为一个文件，按 _original_index 升序排序后去掉该字段。
#   支持合并 GT BDI、Agent 提取各阶段产物、Comparison、Metrics 以及 Metrics Summary。
#
# 用法：
#   bash bdi_bench/run/merge_results.sh gt_bdi
#   bash bdi_bench/run/merge_results.sh agent_bdi
#   bash bdi_bench/run/merge_results.sh comparison
#   bash bdi_bench/run/merge_results.sh agent_verified
#   bash bdi_bench/run/merge_results.sh hard_checks
#   bash bdi_bench/run/merge_results.sh quality_case
#   BATCH_ROOT=output/gt_bdi/compare_runs/001 bash bdi_bench/run/merge_results.sh comparison
#   bash bdi_bench/run/merge_results.sh metrics
#   bash bdi_bench/run/merge_results.sh metrics_summary
#   DRY_RUN=1 bash bdi_bench/run/merge_results.sh gt_bdi   # 只统计不写入
#
# 可调参数（环境变量）：
#   DRY_RUN    - 1=只统计不写入，0=正常合并（默认 0）
#   BATCH_ROOT - 指定批次根目录，默认 output/gt_bdi 或 output/agent_traces_llm
#   OUTPUT     - 指定合并输出文件，默认按类型写到原位置
# ============================================================================

set -e

DRY_RUN="${DRY_RUN:-0}"
BATCH_ROOT="${BATCH_ROOT:-}"
OUTPUT_OVERRIDE="${OUTPUT:-}"

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$PROJECT_ROOT"

TYPE="${1:-}"
if [ -z "$TYPE" ]; then
    echo "用法: bash bdi_bench/run/merge_results.sh <类型>"
    echo "类型: gt_bdi | gt_clusters | reasoning_steps | agent_cases | agent_raw_traces | agent_extracted | agent_verified | agent_bdi | comparison | cluster_comparison | hard_checks | quality_case | semantic_case | agent_proxy_case | metrics | cluster_metrics | metrics_summary"
    exit 1
fi

case "$TYPE" in
    gt_bdi)
        ROOT="${BATCH_ROOT:-output/gt_bdi}"
        PATTERN="${ROOT}/batch_*/gt_bdi.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/gt_bdi/gt_bdi.jsonl}"
        LABEL="GT BDI"
        ;;
    gt_clusters)
        ROOT="${BATCH_ROOT:-output/gt_cluster_bdi}"
        PATTERN="${ROOT}/batch_*/gt_clusters.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/gt_cluster_bdi/gt_clusters.jsonl}"
        LABEL="GT Clusters"
        ;;
    reasoning_steps)
        ROOT="${BATCH_ROOT:-output/reasoning_steps}"
        PATTERN="${ROOT}/batch_*/reasoning_steps.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/reasoning_steps/reasoning_steps.jsonl}"
        LABEL="Reasoning Steps"
        ;;
    agent_cases)
        ROOT="${BATCH_ROOT:-output/agent_traces_llm}"
        PATTERN="${ROOT}/batch_*/bdi_cases_from_output.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/agent_traces_llm/bdi_cases_from_output.jsonl}"
        LABEL="Agent Cases"
        ;;
    agent_raw_traces)
        ROOT="${BATCH_ROOT:-output/agent_traces_llm}"
        PATTERN="${ROOT}/batch_*/bdi_raw_traces_from_output.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/agent_traces_llm/bdi_raw_traces_from_output.jsonl}"
        LABEL="Agent Raw Traces"
        ;;
    agent_extracted)
        ROOT="${BATCH_ROOT:-output/agent_traces_llm}"
        PATTERN="${ROOT}/batch_*/bdi_extracted_from_output.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/agent_traces_llm/bdi_extracted_from_output.jsonl}"
        LABEL="Agent Extracted"
        ;;
    agent_verified)
        ROOT="${BATCH_ROOT:-output/agent_traces_llm}"
        PATTERN="${ROOT}/batch_*/bdi_verified_from_output.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/agent_traces_llm/bdi_verified_from_output.jsonl}"
        LABEL="Agent Verified"
        ;;
    agent_bdi)
        ROOT="${BATCH_ROOT:-output/agent_traces_llm}"
        PATTERN="${ROOT}/batch_*/bdi_agent_traces_from_output.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/agent_traces_llm/bdi_agent_traces_from_output.jsonl}"
        LABEL="Agent BDI"
        ;;
    comparison)
        ROOT="${BATCH_ROOT:-output/gt_bdi}"
        PATTERN="${ROOT}/batch_*/comparison.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/gt_bdi/comparison.jsonl}"
        LABEL="Comparison"
        ;;
    cluster_comparison)
        ROOT="${BATCH_ROOT:-output/gt_cluster_bdi}"
        PATTERN="${ROOT}/batch_*/cluster_comparison.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/gt_cluster_bdi/cluster_comparison.jsonl}"
        LABEL="Cluster Comparison"
        ;;
    hard_checks)
        ROOT="${BATCH_ROOT:-output/gt_proxy/judge_batches}"
        PATTERN="${ROOT}/batch_*/hard_checks.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/gt_proxy/hard_checks.jsonl}"
        LABEL="Hard Checks"
        ;;
    quality_case)
        ROOT="${BATCH_ROOT:-output/gt_proxy/judge_batches}"
        PATTERN="${ROOT}/batch_*/quality_case.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/gt_proxy/quality_case.jsonl}"
        LABEL="Quality Case"
        ;;
    semantic_case)
        ROOT="${BATCH_ROOT:-output/agent_proxy/judge_batches}"
        PATTERN="${ROOT}/batch_*/semantic_case.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/agent_proxy/semantic_case.jsonl}"
        LABEL="Agent Semantic Case"
        ;;
    agent_proxy_case)
        ROOT="${BATCH_ROOT:-output/agent_proxy/judge_batches}"
        PATTERN="${ROOT}/batch_*/agent_proxy_case.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/agent_proxy/agent_proxy_case.jsonl}"
        LABEL="Agent Proxy Case"
        ;;
    metrics)
        ROOT="${BATCH_ROOT:-output/gt_bdi}"
        PATTERN="${ROOT}/batch_*/gt_metrics_case_batch_*.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/gt_bdi/gt_metrics_case.jsonl}"
        LABEL="Metrics"
        ;;
    cluster_metrics)
        ROOT="${BATCH_ROOT:-output/gt_cluster_bdi}"
        PATTERN="${ROOT}/batch_*/cluster_metrics_case*.jsonl"
        OUTPUT="${OUTPUT_OVERRIDE:-output/gt_cluster_bdi/cluster_metrics_case.jsonl}"
        LABEL="Cluster Metrics"
        ;;
    metrics_summary)
        PATTERN=""
        OUTPUT="output/gt_bdi/gt_metrics_summary.json"
        LABEL="Metrics Summary"
        ;;
    *)
        echo "未知类型: $TYPE"
        echo "支持: gt_bdi | gt_clusters | reasoning_steps | agent_cases | agent_raw_traces | agent_extracted | agent_verified | agent_bdi | comparison | cluster_comparison | hard_checks | quality_case | semantic_case | agent_proxy_case | metrics | cluster_metrics | metrics_summary"
        exit 1
        ;;
esac

echo "=========================================="
echo "合并 $LABEL 批次文件"
echo "=========================================="

if [ "$TYPE" = "metrics_summary" ]; then
python3 -c "
import sys
sys.path.insert(0, '.')

from collections import defaultdict
from statistics import mean

from bdi_bench.gt_metrics import GT_METRIC_KEYS, _aggregate_gt_metrics, _group_key
from bdi_bench.io_utils import iter_jsonl, write_json

case_rows = list(iter_jsonl('output/gt_bdi/gt_metrics_case.jsonl'))

grouped = defaultdict(list)
for row in case_rows:
    grouped[_group_key(row)].append(row)

summary = {
    'input': {
        'agent_traces_path': 'output/agent_traces_llm/bdi_agent_traces_from_output.jsonl',
        'comparison_path': 'output/gt_bdi/comparison.jsonl',
        'case_output_path': 'output/gt_bdi/gt_metrics_case.jsonl',
    },
    'totals': {
        'cases': len(case_rows),
        'short_trace_cases': sum(1 for r in case_rows if r.get('short_trace')),
        'avg_turns_per_case': round(mean([r.get('turn_count', 0) for r in case_rows]), 6) if case_rows else 0.0,
    },
    'metrics_overall': _aggregate_gt_metrics(case_rows),
    'metrics_by_group': {
        key: {'cases': len(rows), 'metrics': _aggregate_gt_metrics(rows)}
        for key, rows in grouped.items()
    },
    'metrics_per_case': [
        {
            'case_id': row.get('case_id'),
            'ground_truth': row.get('ground_truth', ''),
            'stage': row.get('stage'),
            'model': row.get('model'),
            'architecture': row.get('architecture'),
            'turn_count': row.get('turn_count'),
            'agent_count': row.get('agent_count'),
            'metrics': row.get('metrics'),
            'gt_comparison': row.get('gt_comparison'),
        }
        for row in case_rows
    ],
}

write_json('output/gt_bdi/gt_metrics_summary.json', summary)
print(f'汇总写入完成: {len(case_rows)} cases, {len(GT_METRIC_KEYS)} metrics')
"
echo "=========================================="
exit 0
fi

python3 -c "
import json
import glob
import sys

pattern = '$PATTERN'
output_path = '$OUTPUT'
dry_run = $DRY_RUN
merge_type = '$TYPE'

batch_files = sorted(glob.glob(pattern))
if not batch_files:
    print('未找到批次文件: ' + pattern)
    sys.exit(0)

print(f'找到 {len(batch_files)} 个批次文件:')
total_in = 0
for f in batch_files:
    with open(f) as fp:
        count = sum(1 for _ in fp)
    total_in += count
    print(f'  {f} ({count} 条)')

all_rows = []
seen_keys = set()
duplicates = 0

for f in batch_files:
    with open(f) as fp:
        for line in fp:
            row = json.loads(line)
            if merge_type in {'agent_raw_traces', 'agent_extracted', 'agent_verified'}:
                key = '|'.join([
                    str(row.get('run_id')),
                    str(row.get('case_id')),
                    str(row.get('stage')),
                    str(row.get('turn_id')),
                    str(row.get('speaker_id')),
                ])
            else:
                key = f\"{row.get('case_id')}|{row.get('stage')}\"
            if key not in seen_keys:
                seen_keys.add(key)
                all_rows.append(row)
            else:
                duplicates += 1

all_rows.sort(key=lambda r: r.get('_original_index', 999999))

for row in all_rows:
    row.pop('_original_index', None)

print(f'')
print(f'合并前总条数: {total_in}')
print(f'去重后条数: {len(all_rows)}')
print(f'去重丢弃: {duplicates}')

if not dry_run:
    with open(output_path, 'w') as fp:
        for row in all_rows:
            fp.write(json.dumps(row, ensure_ascii=False) + '\\n')
    print(f'')
    print(f'已写入: {output_path}')
else:
    print('')
    print('(dry run，未写入)')
"

echo "=========================================="
