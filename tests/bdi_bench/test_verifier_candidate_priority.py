import json

from bdi_bench.llm_client import LLMConfig
from bdi_bench.llm_verifier import verify_grounding_llm
import bdi_bench.llm_verifier as llm_verifier


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_verifier_prefers_extractor_candidate_ids(tmp_path, monkeypatch) -> None:
    def fake_generate_json(**kwargs):
        return (
            {
                "label": "supported",
                "best_evidence_ids": ["ev2"],
                "score": 0.92,
                "brief_reason": "supported",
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
    output_path = tmp_path / "verified.jsonl"

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "c1",
                "stage": "initial",
                "evidence_bank": [
                    {"evidence_id": "ev1", "sentence_text": "Myocardial injury with elevated troponin."},
                    {"evidence_id": "ev2", "sentence_text": "Troponin elevation observed in labs."},
                    {"evidence_id": "ev3", "sentence_text": "Elevated troponin suggests acute injury."},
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
                        "text": "Troponin elevation indicates myocardial injury.",
                        "concept_id": "c1",
                        "polarity": "affirm",
                        "certainty": 0.9,
                        "candidate_evidence_ids": ["ev2"],
                    }
                ],
            }
        ],
    )

    summary = verify_grounding_llm(
        extracted_path=str(extracted_path),
        case_jsonl_path=str(cases_path),
        output_path=str(output_path),
        llm_cfg=LLMConfig(provider="x", model="x", base_url="https://example.com", api_key="k"),
        candidate_top_k=3,
        max_retries=0,
    )

    assert summary["beliefs_total"] == 1

    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    belief = rows[0]["beliefs"][0]
    assert belief["candidate_evidence_ids"][0] == "ev2"
    assert len(belief["candidate_evidence_ids"]) == 3
