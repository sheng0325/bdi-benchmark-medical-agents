# BDI 抽取格式规范 v1（格式优先，SCI 复现版）

本文档冻结 BDI 抽取第一阶段规范：先统一数据格式与口径，再进入全量评测。

## 1. 版本与固定参数

- 规范版本：`bdi_extraction_v1`
- Intention 标签版本：`configs/bdi/intention_v1.json`
- 抽取配置版本：`configs/bdi/extraction_config_v1.json`
- Evidence 粒度：句级
- 关键阈值：`support_tau=0.70`，`concept_merge_tau=0.85`
- 默认抽取模式：`llm`
- 默认验证模式：`llm`
- 模型配置：
  - API 配置：`configs/config_list.json`（统一管理所有模型的 API key/base_url）
  - 运行时参数：`configs/bdi/model_provider.yaml`（temperature、timeout 等）

## 2. CLI 接口

1. `python bdi_convert_cases.py --input dataset/rare_disease_302.json --output data/bdi_cases.jsonl`
2. `python bdi_normalize_trace.py --input_dir output --output data/bdi_raw_traces.jsonl`
3. `python bdi_evidence_bank_audit.py --cases data/bdi_cases.jsonl --output reports/evidence_bank_quality.json`
4. `python bdi_extract.py --raw_traces data/bdi_raw_traces.jsonl --cases data/bdi_cases.jsonl --output data/bdi_extracted.jsonl --quality_profile high_linkage`
5. `python bdi_ground_verify.py --extracted data/bdi_extracted.jsonl --cases data/bdi_cases.jsonl --output data/bdi_verified.jsonl --quality_profile high_linkage --link_policy trace`
6. `python bdi_audit_report.py --verified data/bdi_verified.jsonl --output reports/bdi_extraction_quality.json`

### 模型配置

**API 配置统一在 `configs/config_list.json` 管理**：

```json
{
    "model": "deepseek-ai/DeepSeek-V3.2",
    "api_key": "your_api_key",
    "base_url": "https://api.siliconflow.cn/v1",
    "tags": ["siliconflow-deepseek-v3.2"],
    "price": [0.5, 1.0]
}
```

**运行时参数在 `configs/bdi/model_provider.yaml` 配置**：

```yaml
model_tag: siliconflow-deepseek-v3.2  # 引用 config_list.json 中的 tag
temperature: 0
timeout: 120
max_retries: 3
```

切换模型：修改 `model_provider.yaml` 中的 `model_tag` 为 `config_list.json` 中定义的 tag（如 `deepseek-chat`、`qwen-max-latest`、`siliconflow-deepseek-v3.2` 等）。

### API 抽取（默认）

```bash
python bdi_extract.py \
  --mode llm \
  --model_config configs/bdi/model_provider.yaml \
  --raw_traces data/bdi_raw_traces.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/bdi_extracted_llm_v1.jsonl \
  --summary reports/bdi_extract_llm_v1_summary.json

python bdi_ground_verify.py \
  --mode llm \
  --model_config configs/bdi/model_provider.yaml \
  --extracted data/bdi_extracted_llm_v1.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/bdi_verified_llm_v1.jsonl \
  --summary reports/bdi_verify_llm_v1_summary.json
```

### 30例试运行

```bash
python bdi_extract.py \
  --mode llm \
  --model_config configs/bdi/model_provider.yaml \
  --raw_traces data/bdi_raw_traces.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/pilot_bdi_extracted_llm_v1.jsonl \
  --max_cases 30 \
  --summary reports/pilot_llm_extract_summary.json

python bdi_ground_verify.py \
  --mode llm \
  --model_config configs/bdi/model_provider.yaml \
  --extracted data/pilot_bdi_extracted_llm_v1.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/pilot_bdi_verified_llm_v1.jsonl \
  --max_cases 30 \
  --summary reports/pilot_llm_verify_summary.json

python bdi_audit_report.py \
  --verified data/pilot_bdi_verified_llm_v1.jsonl \
  --output reports/pilot_llm_quality.json
```

## 3. 四类 Schema

- `schemas/case_bdi_record.schema.json`
- `schemas/turn_raw_record.schema.json`
- `schemas/turn_bdi_record.schema.json`
- `schemas/turn_verified_record.schema.json`

## 4. Speaker 恢复规则（解决 name 缺失）

当原始消息缺少 `name` 时，按以下顺序恢复：

1. 首轮且包含 `Here is a patient case for analysis` -> `speaker_id=Admin`。
2. 包含 `Medical Supervisor` 或 `Supervisor` -> `speaker_id=Supervisor`。
3. 包含 `Doctor` 或 `Specialist` -> `speaker_id=DoctorPanel`。
4. 其余 -> `speaker_id=Unknown`。

并输出 `speaker_recovery_confidence` 以便审计。

## 5. 抽取流程（双阶段）

1. **A: Normalize**  
   原会话转 `TurnRawRecord`。
2. **B: Sidecar Extract**  
   每轮抽取 `beliefs/desires/intentions`，写入 `TurnBDIRecord`。
3. **C: Ground Verify**  
   belief 与 evidence 对齐，标注 `supported/partial/unsupported`，写入 `TurnVerifiedRecord`。
4. **D: Audit**  
   输出质量报告，检查可复现与可审计指标。

## 6. 质量验收阈值

- `schema_valid_rate >= 0.98`
- `evidence_link_rate >= 0.90`
- `unsupported_belief_computable_rate = 1.00`

## 7. 与后续评测阶段解耦

本规范只负责“格式与可靠性”；不在本阶段输出模型优劣结论。  
后续指标计算统一从 `data/bdi_verified.jsonl` 读取。

## 8. 人工校准报告接口（50例双评审）

```bash
python bdi_human_calibration.py \
  --human_labels data/human_labels_50cases.jsonl \
  --predicted data/bdi_verified_llm_v1.jsonl \
  --output_report reports/human_calibration_50cases.json \
  --output_disagreements reports/human_llm_disagreement_cases.jsonl
```
