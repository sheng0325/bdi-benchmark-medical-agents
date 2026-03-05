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


