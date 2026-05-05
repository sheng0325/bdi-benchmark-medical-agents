python3 bdi_ground_verify.py \
  --mode llm \
  --model_config configs/bdi/model_provider.yaml \
  --extracted data/pilot_bdi_extracted_llm_v1.jsonl \
  --cases data/bdi_cases.jsonl \
  --output data/pilot_bdi_verified_llm_v1.jsonl \
  --max_cases 30 \
  --summary reports/pilot_llm_verify_summary.json