# Agent Trace Scripts

这个目录集中放置 agent 专用的提取与评测脚本，避免和主流程脚本混杂。

## 文件说明

- `bdi_build_agent_trace.py`
  - 输入 `verified + cases`，输出 `agent_dialogue_bdi_trace` sidecar。
- `bdi_agent_trace_from_output_dir.py`
  - 从 `output/.../<trial>/` 目录批量抽取（会自动跑 convert/normalize/extract/verify/build）。
  - 仅做提取准备，不做指标打分。
- `bdi_eval_metrics.py`
  - 基于 sidecar trace 计算 BDI 指标（与提取步骤解耦）。

## 快速运行

```bash
python3 agent_trace/bdi_agent_trace_from_output_dir.py \
  --input_dir output/MAC/inital/deepseek-chat/4-10/1 \
  --output_dir reports/agent_trace_from_output_mac_initial_4-10_1 \
  --extract_mode rule \
  --verify_mode lexical
```

或使用 `example/` 下封装脚本：

```bash
bash example/bdi_agent_trace_extract_dir.sh \
  output/MAC/inital/deepseek-chat/4-10/1 \
  reports/agent_trace_from_output_mac_initial_4-10_1
```
