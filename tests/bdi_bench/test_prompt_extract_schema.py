from bdi_bench.prompt_templates import build_extract_turn_prompt


def test_extract_prompt_contains_evidence_constraints() -> None:
    prompt = build_extract_turn_prompt(
        case_id="c1",
        stage="initial",
        speaker_id="Supervisor",
        speaker_role="supervisor",
        turn_id=2,
        content_chunk="Troponin is elevated and ECG shows T-wave inversion.",
        chunk_index=1,
        chunk_total=1,
        input_sections={"Clinical Presentation": "Chest pain with elevated troponin."},
        candidate_evidences=[
            {"evidence_id": "ev1", "sentence_text": "Troponin is elevated."},
            {"evidence_id": "ev2", "sentence_text": "ECG shows T-wave inversion."},
        ],
        max_beliefs_per_turn=6,
    )

    assert "Candidate evidence" in prompt
    assert "ev1" in prompt and "Troponin is elevated." in prompt
    assert "ev2" in prompt and "ECG shows T-wave inversion." in prompt
    assert "beliefs length MUST be <= 6" in prompt
    assert "candidate_evidence_ids MUST contain 1-2 IDs" in prompt
    assert "Do NOT use external medical guidelines" in prompt
    assert "Prefer short, evidence-grounded paraphrases" in prompt
