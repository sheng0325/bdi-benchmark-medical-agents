import json

from bdi_bench.evidence_bank_audit import build_evidence_bank_audit_report


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_evidence_bank_audit_report_passes_for_clean_cases(tmp_path) -> None:
    cases_path = tmp_path / "cases.jsonl"
    report_path = tmp_path / "report.json"
    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "c1",
                "stage": "inital",
                "parse_error": None,
                "evidence_bank": [
                    {
                        "evidence_id": "case:c1:inital:Clinical_Presentation:0",
                        "section": "Clinical Presentation",
                        "sentence_text": "Patient had persistent chest pain for five days.",
                        "char_start": 0,
                        "char_end": 47,
                        "source_field": "Clinical Presentation",
                    }
                ],
            }
        ],
    )

    report = build_evidence_bank_audit_report(cases_path=str(cases_path), output_path=str(report_path))
    assert report["overall_pass"] is True
    assert report["quality_metrics"]["parse_error_count"] == 0


def test_evidence_bank_audit_report_fails_for_zero_bank_and_bad_id(tmp_path) -> None:
    cases_path = tmp_path / "cases.jsonl"
    report_path = tmp_path / "report.json"
    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "c1",
                "stage": "inital",
                "parse_error": "unable_to_parse_embedded_json",
                "evidence_bank": [],
            },
            {
                "case_id": "c2",
                "stage": "follow_up",
                "parse_error": None,
                "evidence_bank": [
                    {
                        "evidence_id": "bad-id",
                        "section": "Clinical Presentation",
                        "sentence_text": "Too short.",
                        "char_start": 5,
                        "char_end": 3,
                        "source_field": "Clinical Presentation",
                    }
                ],
            },
        ],
    )

    report = build_evidence_bank_audit_report(cases_path=str(cases_path), output_path=str(report_path))
    assert report["overall_pass"] is False
    assert report["quality_metrics"]["parse_error_count"] == 1
    assert report["quality_metrics"]["zero_evidence_bank_record_count"] == 1
    assert report["quality_metrics"]["malformed_evidence_id_count"] >= 1
    assert report["quality_metrics"]["invalid_char_span_count"] >= 1
