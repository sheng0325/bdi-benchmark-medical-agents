# BDI Benchmark - Ground Truth Comparison Pipeline

## 项目目标

建立一个 **BDI Benchmark 系统**，用于评测多智能体医疗诊断系统的推理过程质量。核心研究目标是：医疗诊断不能只看答案正确与否，需要验证"证据链是否充分"——即 Agent 的诊断推理是否有正确的证据支撑。

---

## 流水线架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          BDI Benchmark Pipeline                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  提取 GT BDI (extract_gt_bdi.sh)                                             │
│  ┌──────────────────┐         ┌──────────────────┐                         │
│  │ data/            │   LLM   │ output/gt_bdi/   │                         │
│  │ bdi_cases.jsonl  │ ──────> │ gt_bdi.jsonl     │                         │
│  └──────────────────┘         └──────────────────┘                         │
│                                                                              │
│  提取 Agent BDI (extract_agent_bdi.sh)                                        │
│  ┌──────────────────┐         ┌──────────────────┐                         │
│  │ output/MAC/...   │   LLM   │ agent_traces.    │                         │
│  │ 对话日志          │ ──────> │ jsonl            │                         │
│  └──────────────────┘         └──────────────────┘                         │
│                                                                              │
│  对比 BDI (compare_bdi.sh)  ← GT 和 Agent 可并行提取，完成后执行对比           │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐          │
│  │ gt_bdi.jsonl     │  │ agent_traces.    │  │ comparison.      │          │
│  │                  │ +│ jsonl            │ >│ jsonl            │          │
│  └──────────────────┘  └──────────────────┘  └──────────────────┘          │
│          3 层匹配：L1 精确 → L2 语义 → L3 LLM（额度耗尽自动回退 L2-only）     │
│                                                                              │
│  计算指标 (eval_metrics.sh)                                                   │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐          │
│  │ agent_traces.    │  │ comparison.      │  │ gt_metrics_*.    │          │
│  │ jsonl            │ +│ jsonl            │ >│ jsonl/json       │          │
│  └──────────────────┘  └──────────────────┘  └──────────────────┘          │
│               20 项指标（16 原有 + 4 GT 对比），per-case 粒度输出              │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 一键运行

```bash
# 完整流水线（顺序执行）
bash bdi_bench/run/run_all.sh

# 测试模式（10 cases）
LIMIT=10 bash bdi_bench/run/run_all.sh

# 跳过已完成的提取步骤
SKIP_EXTRACT_GT=1 SKIP_EXTRACT_AGENT=1 bash bdi_bench/run/run_all.sh
```

### 分步运行（GT 和 Agent 可并行）

终端 1:
```bash
bash bdi_bench/run/extract_gt_bdi.sh
```

终端 2（同时）:
```bash
bash bdi_bench/run/extract_agent_bdi.sh
```

都完成后:
```bash
bash bdi_bench/run/compare_bdi.sh
bash bdi_bench/run/eval_metrics.sh
```

---

## Shell 脚本清单（`bdi_bench/run/`）

| 文件 | 功能 | 可调参数 |
|------|------|----------|
| `run_all.sh` | 一键运行完整流水线 | `MODEL_TAG`, `LIMIT`, `SKIP_EXTRACT_GT`, `SKIP_EXTRACT_AGENT` |
| `extract_gt_bdi.sh` | 提取 Ground Truth BDI | `MODEL_TAG`, `MAX_BELIEFS`, `TEMPERATURE`, `SKIP_EXISTING`, `LIMIT` |
| `extract_agent_bdi.sh` | LLM 提取 Agent BDI | `MODEL_TAG`, `INPUT_DIR`, `OUTPUT_DIR`, `EXTRACT_MODE`, `VERIFY_MODE`, `REQUEST_INTERVAL`, `MAX_CASES` |
| `compare_bdi.sh` | 3 层匹配对比 GT vs Agent | `MODEL_TAG`, `L2_THRESHOLD`, `L3_RANGE_LOW/HIGH`, `TEMPERATURE`, `GT_BDI_PATH`, `AGENT_TRACES_PATH`, `LIMIT` |
| `eval_metrics.sh` | 计算 20 项指标 + per-case | `AGENT_TRACES_PATH`, `COMPARISON_PATH` |

---

## 核心代码模块（`bdi_bench/`）

| 文件 | 功能 | 修改说明 |
|------|------|----------|
| `gt_bdi_extractor.py` | GT BDI 提取器 | 新建：LLM 提取 gt_beliefs/desires/intentions |
| `bdi_comparator.py` | BDI 对比器 | 新建：3 层匹配 + L3 额度耗尽自动 L2 回退 + concept_id 去重 |
| `gt_metrics.py` | GT 指标计算 | 新建：20 项指标 + per-case 汇总 |
| `llm_client.py` | LLM 客户端 | 修改：新增 `load_llm_config_by_tag()` |
| `constants.py` | 常量定义 | 修改：新增 `GT_COMPARISON_DEFAULTS` |
| `prompt_templates.py` | Prompt 模板 | 修改：新增 GT 提取 + LLM 判定 prompts |
| `metrics.py` | 原有 16 项指标 | 修改：新增 `metrics_per_case` 字段 |
| `text_utils.py` | 文本工具 | 无修改 |
| `io_utils.py` | I/O 工具 | 无修改 |

---

## 3 层匹配机制

```
L1: 精确匹配
    ├── 文本归一化后完全相同
    └── Score = 5

L2: 语义相似度
    ├── Lexical overlap (Jaccard + containment)
    ├── score >= l2_threshold (默认 0.6) → 匹配
    └── l3_range_low <= score < l3_range_high → 触发 L3

L3: LLM 判定
    ├── LLM 评分 0-5
    ├── score >= l3_score_threshold (默认 4) → 匹配
    └── 额度耗尽后自动回退到 L2-only（保守策略，模糊区间按不匹配处理）
```

---

## 新增 4 项 GT 对比指标

| 指标 | 名称 | 公式 | 含义 |
|------|------|------|------|
| **BC** | Belief Coverage | `\|B_match\| / \|B_GT\|` | 被正确识别的 GT belief 比例 |
| **BD** | Desire Coverage | `\|D_match\| / \|D_GT\|` | 被正确识别的 GT desire 比例 |
| **BF** | Belief Gap | `1 - BC` | 未覆盖的 GT belief 比例 |
| **DC_acc** | Diagnosis Correctness | `diagnosis_match_score / 5` | 对话中明确给出的最终诊断与 GT 的语义匹配程度 |

`DC_acc` 从模型发言中的显式诊断文本解析，例如 Markdown 里的 `Final Diagnosis`、`Most Likely Diagnosis`、`Most Likely`、`Unified Diagnostic Statement`，或 fenced JSON summary 中的同义字段。确定性格式情况（如 exact / normalized-exact）直接按规则给分；同义词、缩写、疾病别名、上位/下位诊断等语义情况交给 LLM judge 以 0-5 分打分，并归一化为 0-1。它不从 BDI desire 计算，也不使用 `achieved_goals_union`，因为后者只是任务完成目标 ID，不是诊断文本。

---

## 指标汇总结构

`gt_metrics_summary.json` 包含三层汇总：

```json
{
  "metrics_overall": {         // 全局聚合（mean/std/min/max）
    "EC": {"mean": 0.5, "std": 0.1, ...},
    ...
  },
  "metrics_by_group": {        // 按 architecture|stage|model 分组
    "MAC|inital|deepseek-chat": {
      "cases": 10,
      "metrics": {...}
    }
  },
  "metrics_per_case": [        // 每个 case 的完整指标（per-case 粒度）
    {
      "case_id": "37470964",
      "ground_truth": "Trisomy 18",
      "stage": "inital",
      "model": "deepseek-chat",
      "architecture": "MAC",
      "turn_count": 4,
      "agent_count": 3,
      "metrics": {"EC": 0.5, "BV": 2.5, ..., "BC": 0.7, "BD": 0.8, "BF": 0.3, "DC_acc": 1},
      "diagnosis_evaluation": {
        "ground_truth": "Trisomy 18",
        "final_diagnosis_candidate": "Trisomy 18",
        "candidate_source": "turn:4:markdown:final diagnosis",
        "match_method": "exact"
      },
      "gt_comparison": {
        "gt_belief_count": 14,
        "agent_belief_count": 10,
        "matched_beliefs": 10,
        ...
      }
    },
    ...
  ]
}
```

---

## 数据流

```
dataset/rare_disease_302.json (原始病例)
         │
         ▼ (预处理)
data/bdi_cases.jsonl (BDI case 格式，302 cases × 2 stages = 604 条)
         │
         ▼ extract_gt_bdi.sh
output/gt_bdi/gt_bdi.jsonl (GT BDI)
         │
         │     output/MAC/.../ (对话日志)
         │              │
         │              ▼ extract_agent_bdi.sh
         │     output/agent_traces_llm/bdi_agent_traces_from_output.jsonl
         │              │
         ▼              ▼
         └──── compare_bdi.sh ────┐
                                    │
                                    ▼
                      output/gt_bdi/comparison.jsonl
                                    │
                                    ▼ eval_metrics.sh
                      output/gt_bdi/gt_metrics_case.jsonl
                      output/gt_bdi/gt_metrics_summary.json
```

---

## Bug 修复记录

### L3 截断修复

**问题**：`max_l3_calls` 额度耗尽后 `break`，剩余 GT beliefs/desires 直接跳过，但 BC/BD 的分母仍用全量 GT 数，导致指标系统性偏低。

**修复**：`break` → 调用 `_compare_single_belief_l2_only()` / `_compare_single_desire_l2_only()` 回退到 L1+L2 判定，不跳过任何 GT 条目。模糊区间按不匹配处理（保守策略），结果标记 `"match_method": "l2_fallback"`。

### 无 ID belief/desire 丢失修复

**问题**：`belief_id` 为空时 `if belief_id and ...` 为 False，整个 belief 被丢弃。

**修复**：用 `concept_id` 回退去重，`dedup_key = belief_id or concept_id or make_concept_id(text)`。

### per-case 指标汇总

**问题**：301 种不同疾病全局平均 BC 无意义。

**修复**：summary 新增 `metrics_per_case` 字段，每个 case 独立输出完整 20 项指标 + gt_comparison 详情。

---

## 自定义参数示例

```bash
# 使用不同的模型
MODEL_TAG=deepseek-chat bash bdi_bench/run/extract_gt_bdi.sh

# 调整 L2 阈值
L2_THRESHOLD=0.7 bash bdi_bench/run/compare_bdi.sh

# 测试模式
LIMIT=10 bash bdi_bench/run/run_all.sh

# 防限流：加大请求间隔
REQUEST_INTERVAL=2.0 bash bdi_bench/run/extract_agent_bdi.sh

# 指定 Agent traces 路径
AGENT_TRACES_PATH=output/agent_traces_llm/bdi_agent_traces_from_output.jsonl \
  bash bdi_bench/run/compare_bdi.sh
```

---

## Python API

```python
from bdi_bench.gt_bdi_extractor import run_gt_bdi_extraction
from bdi_bench.bdi_comparator import run_bdi_comparison
from bdi_bench.gt_metrics import run_gt_metrics_evaluation

# 提取 GT BDI
summary = run_gt_bdi_extraction(
    model_tag="siliconflow-deepseek-v3.2",
    max_beliefs=20,
    temperature=0.0,
)

# 对比
comparison = run_bdi_comparison(
    gt_bdi_path="output/gt_bdi/gt_bdi.jsonl",
    agent_traces_path="output/agent_traces_llm/bdi_agent_traces_from_output.jsonl",
    model_tag="siliconflow-deepseek-v3.2",
    l2_threshold=0.6,
)

# 计算指标
metrics = run_gt_metrics_evaluation()
```

---

## 依赖关系

```
gt_bdi_extractor.py
├── llm_client.py (load_llm_config_by_tag, generate_json)
├── constants.py (GT_COMPARISON_DEFAULTS)
├── prompt_templates.py (GT_EXTRACT_SYSTEM_PROMPT, build_extract_gt_bdi_prompt)
└── io_utils.py (iter_jsonl, write_jsonl)

bdi_comparator.py
├── llm_client.py (load_llm_config_by_tag, generate_json)
├── constants.py (GT_COMPARISON_DEFAULTS)
├── prompt_templates.py (LLM_JUDGE_SYSTEM_PROMPT, build_llm_*_judge_prompt)
├── text_utils.py (lexical_overlap_score, make_concept_id)
└── io_utils.py (iter_jsonl, write_jsonl)

gt_metrics.py
├── metrics.py (_compute_case_metrics, METRIC_KEYS)
└── io_utils.py (iter_jsonl, write_json, write_jsonl)
```
