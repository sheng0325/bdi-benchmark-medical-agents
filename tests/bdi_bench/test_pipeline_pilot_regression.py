import json

from bdi_bench.audit import build_audit_report
from bdi_bench.llm_client import LLMConfig
from bdi_bench.llm_extractor import extract_turn_bdi_llm, extract_turn_bdi_llm_pooled
from bdi_bench.llm_verifier import verify_grounding_llm
import bdi_bench.llm_extractor as llm_extractor
import bdi_bench.llm_verifier as llm_verifier


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_high_precision_pipeline_regression(tmp_path, monkeypatch) -> None:
    def fake_extract_generate_json(**kwargs):
        return (
            {
                "beliefs": [
                    {
                        "text": "Troponin elevation indicates myocardial injury.",
                        "candidate_evidence_ids": ["ev1"],
                        "polarity": "affirm",
                        "certainty": 0.9,
                    },
                    {
                        "text": "All specialists reached full consensus and we should terminate discussion.",
                        "candidate_evidence_ids": ["ev1"],
                        "polarity": "affirm",
                        "certainty": 0.7,
                    },
                    {
                        "text": "Renal biopsy confirms nephritis.",
                        "candidate_evidence_ids": ["ev2"],
                        "polarity": "affirm",
                        "certainty": 0.7,
                    },
                    {
                        "text": "xqzv blorpt qqq",
                        "candidate_evidence_ids": [],
                        "polarity": "affirm",
                        "certainty": 0.6,
                    },
                ],
                "desires": [],
                "intentions": [{"intention_label": "evidence_interpretation"}],
                "extract_confidence": 0.9,
            },
            {
                "retry_count": 0,
                "json_repair_applied": False,
                "error_type": None,
            },
        )

    def fake_verify_generate_json(**kwargs):
        prompt = kwargs.get("prompt", "")
        if "ev1" in prompt:
            best_ids = ["ev1"]
        else:
            best_ids = []
        return (
            {
                "label": "supported",
                "best_evidence_ids": best_ids,
                "score": 0.92,
                "brief_reason": "supported",
            },
            {
                "retry_count": 0,
                "json_repair_applied": False,
                "error_type": None,
            },
        )

    monkeypatch.setattr(llm_extractor, "generate_json", fake_extract_generate_json)
    monkeypatch.setattr(llm_verifier, "generate_json", fake_verify_generate_json)

    cases_path = tmp_path / "cases.jsonl"
    raw_path = tmp_path / "raw.jsonl"
    extracted_path = tmp_path / "extracted.jsonl"
    verified_path = tmp_path / "verified.jsonl"
    audit_path = tmp_path / "audit.json"

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "c1",
                "stage": "initial",
                "input_sections": {"Clinical Presentation": "Chest pain with elevated troponin."},
                "evidence_bank": [
                    {"evidence_id": "ev1", "sentence_text": "Troponin elevation indicates myocardial injury."},
                    {"evidence_id": "ev2", "sentence_text": "Chest pain persisted for five days."},
                    {"evidence_id": "ev3", "sentence_text": "ECG showed lateral T-wave inversion."},
                ],
            }
        ],
    )
    _write_jsonl(
        raw_path,
        [
            {
                "run_id": "r1",
                "case_id": "c1",
                "stage": "initial",
                "turn_id": 1,
                "speaker_id": "Supervisor",
                "speaker_role": "supervisor",
                "content": "Troponin elevation suggests injury. We should terminate discussion.",
                "model": "m",
                "architecture": "a",
            }
        ],
    )

    extract_summary = extract_turn_bdi_llm(
        raw_traces_path=str(raw_path),
        case_jsonl_path=str(cases_path),
        output_path=str(extracted_path),
        llm_cfg=LLMConfig(provider="x", model="x", base_url="https://example.com", api_key="k"),
        max_retries=0,
        evidence_context_top_k=10,
        max_beliefs_per_turn=6,
        belief_min_overlap=0.35,
        filter_meta_beliefs=True,
    )
    assert extract_summary["turns_error"] == 0
    assert extract_summary["belief_count_raw_total"] == 5
    assert extract_summary["belief_count_kept_total"] == 1

    verify_summary = verify_grounding_llm(
        extracted_path=str(extracted_path),
        case_jsonl_path=str(cases_path),
        output_path=str(verified_path),
        llm_cfg=LLMConfig(provider="x", model="x", base_url="https://example.com", api_key="k"),
        candidate_top_k=8,
        max_retries=0,
    )
    assert verify_summary["turns_total"] == 1

    report = build_audit_report(verified_path=str(verified_path), output_path=str(audit_path))
    assert report["quality_metrics"]["schema_valid_rate"] >= 0.98
    assert report["quality_metrics"]["evidence_link_rate"] >= 0.90
    assert report["quality_metrics"]["unsupported_belief_rate"] <= 0.20


def test_pooled_llm_extractor_writes_turns_in_source_order(tmp_path, monkeypatch) -> None:
    def fake_extract_generate_json(**kwargs):
        return (
            {
                "beliefs": [
                    {
                        "text": "Troponin elevation indicates myocardial injury.",
                        "candidate_evidence_ids": ["ev1"],
                        "polarity": "affirm",
                        "certainty": 0.9,
                    }
                ],
                "desires": [],
                "intentions": [{"intention_label": "evidence_interpretation"}],
                "extract_confidence": 0.9,
            },
            {
                "retry_count": 0,
                "json_repair_applied": False,
                "error_type": None,
            },
        )

    monkeypatch.setattr(llm_extractor, "generate_json", fake_extract_generate_json)

    config_path = tmp_path / "config_list.json"
    config_path.write_text(
        json.dumps(
            [
                {"model": "demo", "base_url": "https://example.com", "api_key": "k1", "tags": ["tag-a"]},
                {"model": "demo", "base_url": "https://example.com", "api_key": "k2", "tags": ["tag-b"]},
            ]
        ),
        encoding="utf-8",
    )
    cases_path = tmp_path / "cases.jsonl"
    raw_path = tmp_path / "raw.jsonl"
    extracted_path = tmp_path / "extracted.jsonl"
    checkpoint_path = tmp_path / "pool_tasks.jsonl"
    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "c1",
                "stage": "initial",
                "input_sections": {"Clinical Presentation": "Chest pain with elevated troponin."},
                "evidence_bank": [
                    {"evidence_id": "ev1", "sentence_text": "Troponin elevation indicates myocardial injury."}
                ],
            }
        ],
    )
    _write_jsonl(
        raw_path,
        [
            {
                "run_id": "r1",
                "case_id": "c1",
                "stage": "initial",
                "turn_id": 1,
                "speaker_id": "A",
                "speaker_role": "doctor",
                "content": "Troponin elevation indicates myocardial injury.",
            },
            {
                "run_id": "r1",
                "case_id": "c1",
                "stage": "initial",
                "turn_id": 2,
                "speaker_id": "B",
                "speaker_role": "doctor",
                "content": "Troponin elevation indicates myocardial injury again.",
            },
        ],
    )

    summary = extract_turn_bdi_llm_pooled(
        raw_traces_path=str(raw_path),
        case_jsonl_path=str(cases_path),
        output_path=str(extracted_path),
        config_list_path=str(config_path),
        key_tags=["tag-a", "tag-b"],
        checkpoint_path=str(checkpoint_path),
        chunk_chars=1000,
        request_interval_sec=0,
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
        max_beliefs_per_turn=6,
        belief_min_overlap=0.1,
    )

    rows = [json.loads(line) for line in extracted_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert summary["extract_method"] == "llm_v1_pool"
    assert summary["worker_count"] == 2
    assert [row["turn_id"] for row in rows] == [1, 2]
    assert all(row["parser_status"] == "success" for row in rows)
