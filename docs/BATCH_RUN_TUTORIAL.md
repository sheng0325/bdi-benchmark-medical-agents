# BDI Benchmark 分批运行教程

## 背景

SiliconFlow 等 API 有调用频率和额度限制，一个 API key 跑 302 个 case 可能需要数小时甚至触发限流。如果你有多个 API key，可以分批并行运行，大幅缩短总耗时。

---

## 第一步：配置 API Key

在 `configs/config_list.json` 中添加多个 API key 条目。**每个 key 用不同的 tag 后缀区分**。下面示例用 2 个 key，更多 key 按同样格式继续追加：

```json
[
    ...已有的其他模型...,

    {
        "model": "deepseek-ai/DeepSeek-V3.2",
        "api_key": "sk-aaaa1111bbbb2222cccc3333dddd4444",
        "base_url": "https://api.siliconflow.cn/v1",
        "tags": ["siliconflow-deepseek-v3.2-001"],
        "price": [0.5, 1.0]
    },
    {
        "model": "deepseek-ai/DeepSeek-V3.2",
        "api_key": "sk-eeee5555ffff6666gggg7777hhhh8888",
        "base_url": "https://api.siliconflow.cn/v1",
        "tags": ["siliconflow-deepseek-v3.2-002"],
        "price": [0.5, 1.0]
    }
]
```

**注意**：
- `model` 和 `base_url` 都相同，只有 `api_key` 和 `tags` 不同
- tag 格式：`siliconflow-deepseek-v3.2-001`、`-002`、`-003`...
- 有几个 key 就加几条

---

## 第二步：修改批次脚本的配置区

打开 `bdi_bench/run/batch_extract_gt_bdi.sh` 或直接打开 `bdi_bench/run/run_batch.sh`，修改顶部配置区：

```bash
# API key 配置列表（必须和 config_list.json 中的 tags 一一对应）
API_KEYS=(
    "siliconflow-deepseek-v3.2-001"
    "siliconflow-deepseek-v3.2-002"
)

# 总条数（GT BDI: 302 cases × 2 stages = 604）
TOTAL_LINES=604
```

同理打开 `bdi_bench/run/batch_extract_agent_bdi.sh`：

```bash
API_KEYS=(
    "siliconflow-deepseek-v3.2-001"
    "siliconflow-deepseek-v3.2-002"
)

# 总 case 数（对话日志数量）
TOTAL_CASES=298
```

**脚本会自动计算每批处理多少条，无需手动算。**

---

## 第三步：运行

### 方式 A：每个终端开一个批次（推荐）

如果你现在只有 2 个 key，就开 2 个终端窗口，各跑一批：

```bash
# 终端 1
bash bdi_bench/run/batch_extract_gt_bdi.sh 1

# 终端 2
bash bdi_bench/run/batch_extract_gt_bdi.sh 2

```

Agent BDI 同理：

```bash
# 终端 1
bash bdi_bench/run/batch_extract_agent_bdi.sh 1

# 终端 2
bash bdi_bench/run/batch_extract_agent_bdi.sh 2

```

### 方式 B：后台运行（一个终端搞定）

```bash
# GT BDI: 后台跑全部批次
bash bdi_bench/run/batch_extract_gt_bdi.sh 1 &
bash bdi_bench/run/batch_extract_gt_bdi.sh 2 &
wait

# Agent BDI: 后台跑全部批次
bash bdi_bench/run/batch_extract_agent_bdi.sh 1 &
bash bdi_bench/run/batch_extract_agent_bdi.sh 2 &
wait
```

### 方式 C：GT 和 Agent 同时跑

GT BDI 和 Agent BDI **互相独立**，可以同时跑：

```bash
# GT BDI（按你的 key 数量启动）
bash bdi_bench/run/batch_extract_gt_bdi.sh 1 &
bash bdi_bench/run/batch_extract_gt_bdi.sh 2 &

# Agent BDI（按你的 key 数量启动）
bash bdi_bench/run/batch_extract_agent_bdi.sh 1 &
bash bdi_bench/run/batch_extract_agent_bdi.sh 2 &

wait
```

---

## 第四步：合并

所有批次完成后，合并去重：

```bash
# 合并 GT BDI
bash bdi_bench/run/merge_results.sh gt_bdi

# 合并 Agent BDI
bash bdi_bench/run/merge_results.sh agent_bdi
```

合并后生成：
- `output/gt_bdi/gt_bdi.jsonl`
- `output/agent_traces_llm/bdi_agent_traces_from_output.jsonl`

---

## 第五步：对比 + 指标

```bash
bash bdi_bench/run/compare_bdi.sh
bash bdi_bench/run/eval_metrics.sh
```

---

## 数据分批说明

### GT BDI（604 条，以 2 个 key 为例）

| 批次 | API Key | 处理范围 | 条数 |
|------|---------|----------|------|
| 1 | `-001` | 第 0-301 行 | 302 |
| 2 | `-002` | 第 302-603 行 | 302 |

`TOTAL_LINES=604`，2 个 key → 每批 604/2 = 302 条；更多 key 时脚本自动重算

### Agent BDI（298 个 case，以 2 个 key 为例）

| 批次 | API Key | 处理范围 | Cases |
|------|---------|----------|-------|
| 1 | `-001` | 第 0-148 个 | 149 |
| 2 | `-002` | 第 149-297 个 | 149 |

`TOTAL_CASES=298`，2 个 key → 每批 298/2 = 149 个；更多 key 时脚本自动重算

---

## 目录结构

```
output/gt_bdi/
├── batch_1/gt_bdi.jsonl          # 批次 1 产出
├── batch_2/gt_bdi.jsonl          # 批次 2 产出
├── gt_bdi.jsonl                  # ← 合并后的最终文件
├── comparison.jsonl              # ← 对比结果
├── gt_metrics_case.jsonl         # ← per-case 指标
└── gt_metrics_summary.json       # ← 汇总指标

output/agent_traces_llm/
├── batch_1/                      # 批次 1 产出
│   └── bdi_agent_traces_from_output.jsonl
├── batch_2/                      # 批次 2 产出
│   └── bdi_agent_traces_from_output.jsonl
└── bdi_agent_traces_from_output.jsonl  # ← 合并后的最终文件
```

---

## 常见问题

### Q: 如何确认总数？

```bash
# GT BDI 总条数
wc -l data/bdi_cases.jsonl

# Agent BDI 总 case 数
ls output/MAC/inital/deepseek-chat/4-10/1/*_conversation.json | wc -l
```

### Q: 某一批中途失败了怎么办？

直接重新跑那批即可，脚本有 `skip_existing=1`（断点续传）：

```bash
bash bdi_bench/run/batch_extract_gt_bdi.sh 2   # 只重跑批次 2
```

### Q: 只有 2 个 API key 怎么办？

修改配置区只留 2 行，脚本自动 2 分：

```bash
API_KEYS=(
    "siliconflow-deepseek-v3.2-001"
    "siliconflow-deepseek-v3.2-002"
)
```

### Q: 合并前想预览？

```bash
DRY_RUN=1 bash bdi_bench/run/merge_results.sh gt_bdi
```

### Q: 合并会覆盖已有的 gt_bdi.jsonl 吗？

会。合并脚本从所有 batch 目录读取后重写 `gt_bdi.jsonl`。如果你之前有未分批跑的数据，请先备份。

---

## 完整流程速查

```bash
# 1. 配置 API key（编辑 configs/config_list.json）
# 2. 修改批次脚本配置区（编辑 `run_batch.sh` 或 `batch_extract_*.sh` 中的 `API_KEYS` 和 `TOTAL_*`）
# 3. 分批并行运行
bash bdi_bench/run/batch_extract_gt_bdi.sh 1 &
bash bdi_bench/run/batch_extract_gt_bdi.sh 2 &
bash bdi_bench/run/batch_extract_agent_bdi.sh 1 &
bash bdi_bench/run/batch_extract_agent_bdi.sh 2 &
wait

# 4. 合并
bash bdi_bench/run/merge_results.sh gt_bdi
bash bdi_bench/run/merge_results.sh agent_bdi

# 5. 对比 + 指标
bash bdi_bench/run/compare_bdi.sh
bash bdi_bench/run/eval_metrics.sh
```
