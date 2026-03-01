import json

import bdi_bench.llm_verifier as llm_verifier
from bdi_bench.llm_client import LLMConfig
from bdi_bench.llm_verifier import verify_grounding_llm


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_trace_link_policy_keeps_top_candidate_for_unsupported(tmp_path, monkeypatch) -> None:
    def fake_generate_json(**kwargs):
        return (
            {
                "label": "unsupported",
                "best_evidence_ids": [],
                "score": 0.15,
                "brief_reason": "unsupported",
            },
            {
                "retry_count": 0,
                "json_repair_applied": False,
                "error_type": None,
            },
        )

    monkeypatch.setattr(llm_verifier, "generate_json", fake_generate_json)

    cases_path = tmp_path / "cases.jsonl"
    extracted_path = tmp_path / "extracted.jsonl"
    strict_path = tmp_path / "verified_strict.jsonl"
    trace_path = tmp_path / "verified_trace.jsonl"

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "c1",
                "stage": "initial",
                "evidence_bank": [
                    {"evidence_id": "ev1", "sentence_text": "Troponin elevation indicates injury."},
                    {"evidence_id": "ev2", "sentence_text": "ECG showed T-wave inversion."},
                ],
            }
        ],
    )
    _write_jsonl(
        extracted_path,
        [
            {
                "run_id": "r1",
                "case_id": "c1",
                "stage": "initial",
                "turn_id": 1,
                "speaker_id": "Supervisor",
                "speaker_role": "supervisor",
                "content": "content",
                "model": "m",
                "architecture": "a",
                "desires": [],
                "intentions": [],
                "extract_confidence": 0.9,
                "parser_status": "success",
                "beliefs": [
                    {
                        "belief_id": "b1",
                        "text": "Troponin elevation may not explain all findings.",
                        "concept_id": "c1",
                        "polarity": "affirm",
                        "certainty": 0.7,
                        "candidate_evidence_ids": ["ev2", "ev1"],
                    }
                ],
            }
        ],
    )

    verify_grounding_llm(
        extracted_path=str(extracted_path),
        case_jsonl_path=str(cases_path),
        output_path=str(strict_path),
        llm_cfg=LLMConfig(provider="x", model="x", base_url="https://example.com", api_key="k"),
        candidate_top_k=2,
        max_retries=0,
        link_policy="strict",
    )
    verify_grounding_llm(
        extracted_path=str(extracted_path),
        case_jsonl_path=str(cases_path),
        output_path=str(trace_path),
        llm_cfg=LLMConfig(provider="x", model="x", base_url="https://example.com", api_key="k"),
        candidate_top_k=2,
        max_retries=0,
        link_policy="trace",
    )

    strict_row = json.loads(strict_path.read_text(encoding="utf-8").strip())
    trace_row = json.loads(trace_path.read_text(encoding="utf-8").strip())
    assert strict_row["beliefs"][0]["belief_support"] == "unsupported"
    assert strict_row["beliefs"][0]["verified_evidence_ids"] == []
    assert trace_row["beliefs"][0]["belief_support"] == "unsupported"
    assert trace_row["beliefs"][0]["verified_evidence_ids"] == ["ev2"]
