# Agent Belief Parameter Search

This workflow tunes Agent BDI belief extraction without changing GT BDI.

## Goal

Increase `BC` while controlling belief noise. The selected configuration should improve coverage and pass LLM judge audit, not only maximize automatic scores.

## Pilot Search

Run a 30-case pilot selected from current `gt_metrics_case.jsonl`:

```bash
bash bdi_bench/run/agent_belief_param_search.sh
```

The pilot uses 10 low-BC, 10 middle-BC, and 10 high-BC cases. Outputs are written to:

```text
output/gt_bdi/param_search/
```

Key outputs:

```text
selected_case_ids.txt
param_search_summary.json
param_search_summary.csv
<config_name>/comparison.jsonl
<config_name>/gt_metrics_case.jsonl
<config_name>/judge_audit.jsonl
```

## Search Tracks

| Track | max beliefs/turn | min overlap | evidence top-k | support labels | Purpose |
|---|---:|---:|---:|---|---|
| baseline | 5 | 0.45 | 12 | supported | Current high-linkage reference |
| a_track | 7 | 0.38 | 12 | supported | Recommended paper main-track candidate |
| coverage_balanced | 10 | 0.30 | 15 | supported | Higher coverage with controlled noise |
| high_recall_audit | 12 | 0.25 | 15 | supported,partial | Appendix/high-recall audit only |

## LLM Judge Audit

Enable LLM judge audit with:

```bash
AUDIT_MODEL_TAG=siliconflow-deepseek-v3.2-001 \
bash bdi_bench/run/agent_belief_param_search.sh
```

Audit rows include GT belief, matched Agent belief, evidence IDs, match layer/score, judge score, verdict, and reason.

Verdicts:

```text
correct_match
partial_match
wrong_match
```

Recommended selection gates:

```text
BC improvement over baseline >= 0.05
judge_noise_rate <= 0.15
agent_belief_mean <= 1.3 * gt_belief_mean
```

## Useful Overrides

Run only one track:

```bash
CONFIGS=coverage_balanced bash bdi_bench/run/agent_belief_param_search.sh
```

Print commands without running extraction:

```bash
DRY_RUN=1 bash bdi_bench/run/agent_belief_param_search.sh
```

Use LLM verification during grounding:

```bash
VERIFY_MODE=llm bash bdi_bench/run/agent_belief_param_search.sh
```

After the 30-case pilot, run the best 1-2 configurations on 100 cases, then only run the final selected configuration on all 302 cases.
