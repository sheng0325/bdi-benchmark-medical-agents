## 评测主集，偏 recall
python bdi_extract.py \
  --mode llm \
  --quality_profile high_precision \
  --belief_min_overlap 0.40 \
  --max_beliefs_per_turn 6 \
  --model_config configs/bdi/model_provider.yaml \
  --raw_traces data/bdi_raw_traces.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/bdi_extracted_eval_A.jsonl \
  --summary reports/bdi_extract_eval_A_summary.json \
  --run_manifest reports/bdi_run_manifest_A.json \
  --overwrite

python bdi_ground_verify.py \
  --mode llm \
  --quality_profile high_precision \
  --link_policy strict \
  --candidate_top_k 10 \
  --model_config configs/bdi/model_provider.yaml \
  --extracted data/bdi_extracted_eval_A.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/bdi_verified_eval_A.jsonl \
  --summary reports/bdi_verify_eval_A_summary.json \
  --run_manifest reports/bdi_run_manifest_A.json \
  --overwrite

python bdi_audit_report.py \
  --verified data/bdi_verified_eval_A.jsonl \
  --output reports/bdi_quality_eval_A.json \
  --run_manifest reports/bdi_run_manifest_A.json \
  --overwrite

## 审计合规集，偏 linkage
python bdi_extract.py \
  --mode llm \
  --quality_profile high_linkage \
  --model_config configs/bdi/model_provider.yaml \
  --raw_traces data/bdi_raw_traces.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/bdi_extracted_audit_B.jsonl \
  --summary reports/bdi_extract_audit_B_summary.json \
  --run_manifest reports/bdi_run_manifest_B.json \
  --overwrite

python bdi_ground_verify.py \
  --mode llm \
  --quality_profile high_linkage \
  --link_policy trace \
  --model_config configs/bdi/model_provider.yaml \
  --extracted data/bdi_extracted_audit_B.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/bdi_verified_audit_B.jsonl \
  --summary reports/bdi_verify_audit_B_summary.json \
  --run_manifest reports/bdi_run_manifest_B.json \
  --overwrite

python bdi_audit_report.py \
  --verified data/bdi_verified_audit_B.jsonl \
  --output reports/bdi_quality_audit_B.json \
  --run_manifest reports/bdi_run_manifest_B.json \
  --overwrite



## 单病例直连提取（从 output 会话文件，不依赖预先准备的 302-case bdi_cases）

```bash
bash example/bdi_agent_trace_from_output_case.sh \
  output/MAC/inital/deepseek-chat/4-10/1/3560170_conversation.json \
  output/MAC/inital/deepseek-chat/4-10/1/3560170.json \
  data/bdi_agent_traces_case_3560170.jsonl \
  reports/bdi_agent_trace_case_3560170_summary.json
```

默认使用 `rule + lexical`，不调用 LLM。若要启用 LLM：

```bash
EXTRACT_MODE=llm VERIFY_MODE=llm MODEL_CONFIG=configs/bdi/model_provider.yaml \
  bash example/bdi_agent_trace_from_output_case.sh \
  output/MAC/inital/deepseek-chat/4-10/1/3560170_conversation.json \
  output/MAC/inital/deepseek-chat/4-10/1/3560170.json
```

## 目录级提取（推荐）

你只需要指定一个 trial 目录，例如：

```bash
bash example/bdi_agent_trace_extract_dir.sh \
  output/MAC/inital/deepseek-chat/4-10/1 \
  reports/agent_trace_from_output_mac_initial_4-10_1
```

如果走 LLM，并希望直接使用 `configs/config_list.json` 的 `tags`：

```bash
EXTRACT_MODE=llm VERIFY_MODE=llm \
CONFIG_LIST=configs/config_list.json MODEL_TAG=deepseek-chat \
bash example/bdi_agent_trace_extract_dir.sh \
  output/MAC/inital/deepseek-chat/4-10/1 \
  reports/agent_trace_from_output_mac_initial_4-10_1_llm
```

脚本会自动：
- 读取该目录下所有 `*_conversation.json`
- 若存在同名 `*.json`（如 `3560170.json`）则优先使用它提供病例上下文
- 若不存在同名 `*.json`，则回退从 `*_conversation.json` 首轮内容提取病例上下文
- 输出到一个目录（含中间产物和最终 `bdi_agent_traces_from_output.jsonl`）
- 运行时显示进度条（case 准备进度 + pipeline 步骤进度）

注意：
- 对话信息的核心来源是 `*_conversation.json`
- `*.json` 主要用于补充 `Presentation/Name/Type/Crl`，但不是必须
