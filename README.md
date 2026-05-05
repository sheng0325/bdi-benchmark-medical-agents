# Multi-agent-conversation-for-disease-diagnosis

## Introduction

This repository presents a novel multi-agent conversation framework designed to enhance the capabilities of Large Language Models (LLMs) in diagnosing complex diseases. Our approach, structured under the Autogen framework, allows for in-depth conversations among LLMs, paving the way for more accurate and nuanced disease diagnosis.

## Preprint Article

Our work has been documented in a preprint article titled "One is Not Enough: Multi-Agent Conversation Framework Enhances Rare Disease Diagnostic Capabilities of Large Language Models". For more insights into our study, please visit: https://www.researchsquare.com/article/rs-3757148/v1

Multi Agent Conversation Flow
![image](https://github.com/geteff1/Multi-agent-conversation-for-disease-diagnosis/assets/148701415/357585db-30b8-487d-83f6-1d8640e9ec38)

In 2024-08-26 updates: 1.You may vary the number of doctor agents; 2.You may exclude the supervisor agent; 3.You may assign case specific clinical specialty to doctor agents; 4.You may change the base model of the framework.
**Test Dataset**

302 disease cases were retrieved. Each case was curated as primary consultation and follow-up consultation to test the effectiveness of LLMs in actual clincial scenarios.
![Figure 2](https://github.com/geteff1/Multi-agent-conversation-for-disease-diagnosis/assets/148701415/8762cb39-adaf-42a9-b123-9aef73e578bc)

## Runtime Estimate

The estimated time to run a single case using our framework is approximately 5-10 minutes, varying slightly based on system specifications and network conditions.

## Setup
 * Install anaconda: https://www.anaconda.com/distribution/
 * set up conda environment w/ python 3.8, ex:
    * `conda create --name mac python=3.8`
    * `conda activate mac`
    * `pip install pyautogen==0.2.32`


## Training
You should first set your API, proxy, and corresponding model list in **configs/config_list.json**.
```bash
    {
        "model": "gpt-4o",  # It can be OpenAI's models, or others such as Claude, Gemini, LLaMA 3.1, etc.
        "api_key": "", # your API
        "base_url": "", # base URL
        "tags": [
            "x_gpt4o"
        ]  # You can assign different tags to different models.
    },
```
You can also use locally deployed models, such as oLlama and LiteLLM together. For more details, see "https://microsoft.github.io/autogen/docs/topics/non-openai-models/local-litellm-ollama."
```bash
    {
        "model": "llama3.1", 
        "api_key": "NotRequired",
        "base_url": "http://0.0.0.0:4000",
        "tags": [
            "llama3.1"
        ]
    }
```

All commands should be run under the project root directory.

```bash
sh scripts/train.sh
```

## Evaluation
All commands should be run under the project root directory.

```bash
bash scripts/eval.sh
```

## Results
Results will be saved in a folder named `outputs/`. 

## BDI Extraction Pipeline (Format-First v1)

The repository now includes a reproducible BDI extraction pipeline with frozen schemas and intention transitions.

### Model Configuration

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
```

切换模型：修改 `model_provider.yaml` 中的 `model_tag` 为 `config_list.json` 中定义的 tag。

### CLI Sequence

```bash
python bdi_convert_cases.py \
  --input dataset/rare_disease_302.json \
  --output data/bdi_cases.jsonl \
  --summary reports/bdi_case_conversion_summary.json \
  --run_manifest reports/bdi_run_manifest.json

python bdi_evidence_bank_audit.py \
  --cases data/bdi_cases.jsonl \
  --output reports/evidence_bank_quality.json \
  --run_manifest reports/bdi_run_manifest.json

python bdi_normalize_trace.py \
  --input_dir output \
  --output data/bdi_raw_traces.jsonl \
  --summary reports/bdi_trace_normalize_summary.json \
  --run_manifest reports/bdi_run_manifest.json

python bdi_extract.py \
  --mode llm \
  --quality_profile high_linkage \
  --model_config configs/bdi/model_provider.yaml \
  --raw_traces data/bdi_raw_traces.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/bdi_extracted.jsonl \
  --summary reports/bdi_extract_summary.json \
  --run_manifest reports/bdi_run_manifest.json

python bdi_ground_verify.py \
  --mode llm \
  --quality_profile high_linkage \
  --link_policy trace \
  --model_config configs/bdi/model_provider.yaml \
  --extracted data/bdi_extracted.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/bdi_verified.jsonl \
  --summary reports/bdi_ground_verify_summary.json \
  --run_manifest reports/bdi_run_manifest.json

python bdi_audit_report.py \
  --verified data/bdi_verified.jsonl \
  --output reports/bdi_extraction_quality.json \
  --run_manifest reports/bdi_run_manifest.json
```

### Pilot (30 cases) before full run

```bash
python bdi_extract.py \
  --mode llm \
  --quality_profile high_linkage \
  --model_config configs/bdi/model_provider.yaml \
  --raw_traces data/bdi_raw_traces.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/pilot_bdi_extracted_llm_v1.jsonl \
  --max_cases 30 \
  --summary reports/pilot_llm_extract_summary.json \
  --run_manifest reports/pilot_llm_run_manifest.json

python bdi_ground_verify.py \
  --mode llm \
  --quality_profile high_linkage \
  --link_policy trace \
  --model_config configs/bdi/model_provider.yaml \
  --extracted data/pilot_bdi_extracted_llm_v1.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/pilot_bdi_verified_llm_v1.jsonl \
  --max_cases 30 \
  --summary reports/pilot_llm_verify_summary.json \
  --run_manifest reports/pilot_llm_run_manifest.json

python bdi_audit_report.py \
  --verified data/pilot_bdi_verified_llm_v1.jsonl \
  --output reports/pilot_llm_quality.json \
  --run_manifest reports/pilot_llm_run_manifest.json
```

### A/B Dual Track (SCI main vs audit appendix)

- A track (main evaluation): `*_eval_A*`, `link_policy=strict`, `quality_profile=eval_balanced`
- B track (audit/compliance): `*_audit_B*`, `link_policy=trace`, `quality_profile=high_linkage`
- Keep separate manifests:
  - `reports/bdi_run_manifest_A.json`
  - `reports/bdi_run_manifest_B.json`

Example A-track pilot commands:

```bash
python bdi_extract.py \
  --mode llm \
  --quality_profile eval_balanced \
  --raw_traces data/bdi_raw_traces.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/pilot_bdi_extracted_eval_A.jsonl \
  --summary reports/pilot_extract_eval_A_summary.json \
  --max_cases 30 \
  --run_manifest reports/bdi_run_manifest_A.json

python bdi_ground_verify.py \
  --mode llm \
  --quality_profile eval_balanced \
  --link_policy strict \
  --candidate_top_k 12 \
  --extracted data/pilot_bdi_extracted_eval_A.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/pilot_bdi_verified_eval_A.jsonl \
  --summary reports/pilot_verify_eval_A_summary.json \
  --max_cases 30 \
  --run_manifest reports/bdi_run_manifest_A.json
```

### Human calibration report (50-case dual review)

```bash
python bdi_human_calibration.py \
  --human_labels data/human_labels_50cases.jsonl \
  --predicted data/bdi_verified_llm_v1.jsonl \
  --output_report reports/human_calibration_50cases.json \
  --output_disagreements reports/human_llm_disagreement_cases.jsonl
```

### Versioned Assets

- Extraction spec (CN): `docs/bdi_extraction_format_spec_zh.md`
- Schemas:
  - `schemas/case_bdi_record.schema.json`
  - `schemas/turn_raw_record.schema.json`
  - `schemas/turn_bdi_record.schema.json`
  - `schemas/turn_verified_record.schema.json`
  - `schemas/agent_dialogue_bdi_trace.schema.json`
- Intention transitions: `configs/bdi/intention_v1.json`
- Extraction config: `configs/bdi/extraction_config_v1.json`
- Model config:
  - API 配置: `configs/config_list.json`
  - 运行时参数: `configs/bdi/model_provider.yaml`

## Contributing

We welcome contributions to this project. If you have suggestions for improvements or want to report issues, please feel free to open an issue or submit a pull request.
