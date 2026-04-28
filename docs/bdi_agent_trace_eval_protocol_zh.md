# BDI Agent-Dialogue Trace 评测协议（v1）

本文档定义如何将 `verified` 级 turn 记录转换为 `agent-to-agent` 对话 sidecar trace。  
当前阶段目标是**评测输入准备（schema 化提取）**，不在本步骤计算分数。

## 1. 目标与范围

- 目标：新增独立 sidecar（不破坏现有 `raw/extracted/verified`），用于协作机制评测与论文复现。
- 输入：`data/bdi_verified*.jsonl` + `data/bdi_cases.jsonl`
- 输出：
  - `data/bdi_agent_traces.jsonl`（仅提取后的评测输入）

## 2. 数据格式

Schema: `schemas/agent_dialogue_bdi_trace.schema.json`

顶层字段：
- `trace_id, run_id, case_id, stage, model, architecture`
- `agents[]`: 智能体列表与发言次数
- `turns[]`: sender/receiver、BDI 状态、冲突状态、已达成目标
- `edges[]`: sender->receiver 的对话边（含推断方法与置信度）
- `case_context`: `evidence_bank_ids`, `gold_goals`, `achieved_goals_union`
- `data_presence_flags`: 数据存在性声明（不含任何评分）

## 3. Receiver 推断策略（规则+回退）

1. 显式命名匹配（`Doctor0`/`Supervisor`/专科名）
2. 群体关键词广播（`specialists/team/all`）
3. Supervisor 提问中的专科关键词定向
4. 回退到上一条非自身 speaker
5. 最后回退广播

每轮记录：
- `receiver_infer_method`
- `receiver_infer_confidence`

## 4. 指标字段映射

直接来自 verified：
- `turn_id/speaker_id`
- `beliefs_supported`（默认 `belief_support == supported`）
- `desires/desire_type`
- `intention_label`
- `evidence_bank/gold_goals`

推导字段：
- `unresolved_disagreements`：优先抽取内容中 `Areas of Disagreement*`
- `achieved_goals`：按 `finalization` + 诊断结构关键词推导

## 5. 评分计算（与提取分离，后置步骤）

实现文件：`bdi_bench/metrics.py`

当你确认 schema 提取质量后，再单独执行 `bdi_bench/metrics.py`/`agent_trace/bdi_eval_metrics.py` 计算分数。

## 6. CLI

构建 sidecar：

```bash
python agent_trace/bdi_build_agent_trace.py \
  --verified data/bdi_verified.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/bdi_agent_traces.jsonl \
  --summary reports/bdi_agent_trace_summary.json
```

（可选，后置）计算指标：

```bash
python agent_trace/bdi_eval_metrics.py \
  --agent_traces data/bdi_agent_traces.jsonl \
  --case_output reports/bdi_metrics_case_level.jsonl \
  --summary_output reports/bdi_metrics_summary.json
```

## 7. 提取质量验收建议

- schema 有效率 `>= 0.99`
- receiver 非纯广播率 `>= 0.85`
- `data_presence_flags` 完整率 `>= 0.99`

## 8. 研究贡献价值

- 从终局正确率扩展到协作机制解释（HC/NAPP/SBO/PSE）
- 支持机制假设检验（如 `IT/PSE` 与 `GC` 的关系）
- 支持跨架构可复现比较（MAC / MAC_WS / MAC_WOEXPERT）
- 通过 sidecar + computability flags 提升审稿可复核性
