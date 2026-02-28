python3 bdi_extract.py \
  --mode llm \
  --model_config configs/bdi/model_provider.yaml \
  --raw_traces data/bdi_raw_traces.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/pilot_bdi_extracted_llm_v1.jsonl \
  --max_cases 30 \
  --summary reports/pilot_llm_extract_summary.json