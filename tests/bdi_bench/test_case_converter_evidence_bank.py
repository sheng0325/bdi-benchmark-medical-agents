import json

from bdi_bench.case_converter import convert_cases


def _wrapped_payload(obj):
    text = "Here is the restructured and anonymized medical information in JSON format:\n\n{}".format(
        json.dumps(obj, ensure_ascii=False)
    )
    return json.dumps(text, ensure_ascii=False)


def test_convert_cases_deduplicates_and_splits_long_sentences(tmp_path) -> None:
    long_sentence = (
        "This is a very long sentence for stress testing sentence splitting in the evidence bank "
        "and it intentionally continues with additional details about symptoms findings laboratory "
        "results and chronological events so that the sentence length exceeds two hundred and twenty characters "
        "without introducing misleading content."
    )
    payload_obj = {
        "Basic Information": "A patient in their 30s.",
        "Clinical Presentation": (
            "Fever persisted for 5 days. Fever persisted for 5 days. {} Chest pain was present.".format(long_sentence)
        ),
        "Physical Examination": "Mild tachycardia.",
        "Past Medical History": "No major history.",
        "Initial Test Results": "CRP elevated.",
        "Further Diagnostic Tests": None,
    }
    raw = {
        "Cases": [
            {
                "Case URL": "case-x",
                "Final Name": "dx",
                "Type": "rare",
                "Initial Presentation": _wrapped_payload(payload_obj),
                "Follow-up Presentation": _wrapped_payload(payload_obj),
            }
        ]
    }

    in_path = tmp_path / "raw.json"
    out_path = tmp_path / "cases.jsonl"
    in_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    summary = convert_cases(input_path=str(in_path), output_path=str(out_path))
    assert summary["parse_error_count"] == 0
    assert summary["duplicate_sentence_removed_count"] >= 2
    assert summary["long_sentence_split_count"] >= 2
    assert summary["zero_evidence_bank_record_count"] == 0

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    for row in rows:
        evidence_bank = row["evidence_bank"]
        assert evidence_bank
        sentence_texts = [ev["sentence_text"] for ev in evidence_bank]
        assert len(sentence_texts) == len(set(s.lower() for s in sentence_texts))
        assert all(len(s) <= 220 for s in sentence_texts)
        for ev in evidence_bank:
            assert ev["char_start"] >= 0
            assert ev["char_end"] > ev["char_start"]
