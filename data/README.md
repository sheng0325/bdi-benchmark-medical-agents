# Data Directory

本目录包含 BDI-Bench 基准测试流程中的所有数据文件。

## 文件说明

### 病例数据

| 文件 | 说明 |
|------|------|
| `bdi_cases.jsonl` | 基准病例数据，包含病例基本信息、临床表现、体格检查、病史、初始检查结果、证据库等 |

### 对话轨迹数据

| 文件 | 说明 |
|------|------|
| `bdi_raw_traces.jsonl` | 归一化后的原始对话轨迹，从 `output/` 目录的多智能体对话日志中提取并标准化 |
| `bdi_agent_traces_case_3560170.jsonl` | 单个病例的 agent-dialogue BDI 轨迹示例，包含发送者-接收者关系、轮次级 BDI 状态等 |

### BDI 提取结果

| 文件 | 说明 |
|------|------|
| `bdi_extracted.jsonl` | LLM 提取的 BDI 结果（全量），每条记录对应一个对话轮次的 belief/desire/intention 提取 |
| `bdi_extracted_rule_v1.jsonl` | 规则基线提取的 BDI 结果 |
| `pilot_bdi_extracted_llm_v1.jsonl` | Pilot 子集（30 cases）的 LLM 提取结果 |
| `pilot_bdi_extracted_llm_v1_001.jsonl` | Pilot 提取结果的自动递增版本（避免覆盖） |

### 验证结果

| 文件 | 说明 |
|------|------|
| `bdi_verified.jsonl` | LLM 验证后的 BDI 结果，包含证据链接和支持标签（supported/partial/unsupported） |
| `bdi_verified_lexical_v1.jsonl` | 词汇匹配验证后的 BDI 结果 |
| `pilot_bdi_verified_llm_v1.jsonl` | Pilot 子集的 LLM 验证结果 |
| `pilot_bdi_verified_llm_v1_001.jsonl` | Pilot 验证结果的自动递增版本 |
| `pilot_bdi_verified_llm_v1_001_trace_sim.jsonl` | 包含轨迹相似度分析的 Pilot 验证结果 |

## 数据流程

```
病例数据 (bdi_cases.jsonl)
    ↓
原始对话 (output/*_conversation.json)
    ↓
归一化轨迹 (bdi_raw_traces.jsonl)
    ↓
BDI 提取 (bdi_extracted.jsonl)
    ↓
证据验证 (bdi_verified.jsonl)
    ↓
Agent 轨迹 (bdi_agent_traces_*.jsonl)
```

## Schema 参考

详细的数据格式规范请参考：
- `schemas/case_bdi_record.schema.json` - 病例记录
- `schemas/turn_raw_record.schema.json` - 原始轮次记录
- `schemas/turn_bdi_record.schema.json` - BDI 提取记录
- `schemas/turn_verified_record.schema.json` - 验证记录
- `schemas/agent_dialogue_bdi_trace.schema.json` - Agent 对话轨迹

## 使用示例

```bash
# 查看病例数量
wc -l bdi_cases.jsonl

# 查看某个病例的提取结果
jq 'select(.case_id == "3560170")' bdi_extracted.jsonl

# 统计提取的 belief 数量
jq -s '[.[] | .beliefs | length] | add' bdi_extracted.jsonl
```
