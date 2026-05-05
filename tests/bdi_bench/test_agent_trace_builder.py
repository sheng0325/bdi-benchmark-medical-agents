import json

from bdi_bench.agent_trace_builder import build_agent_traces
from bdi_bench.io_utils import iter_jsonl


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_build_agent_trace_extracts_receivers_conflicts_and_goals(tmp_path):
    cases_path = tmp_path / "cases.jsonl"
    verified_path = tmp_path / "verified.jsonl"
    out_path = tmp_path / "agent_trace.jsonl"

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "c1",
                "stage": "inital",
                "evidence_bank": [
                    {"evidence_id": "ev1", "sentence_text": "A"},
                    {"evidence_id": "ev2", "sentence_text": "B"},
                ],
                "gold_goals": [
                    "produce_most_likely_diagnosis",
                    "produce_differential_diagnoses",
                    "propose_recommended_tests",
                ],
            }
        ],
    )

    _write_jsonl(
        verified_path,
        [
            {
                "run_id": "r1",
                "case_id": "c1",
                "stage": "inital",
                "turn_id": 1,
                "speaker_id": "Admin",
                "speaker_role": "admin",
                "content": "Please review this patient case.",
                "model": "m",
                "architecture": "a",
                "beliefs": [
                    {
                        "belief_id": "b1",
                        "concept_id": "c:one",
                        "belief_support": "supported",
                        "verified_evidence_ids": ["ev1"],
                    }
                ],
                "desires": [{"desire_id": "d1", "text": "make diagnosis", "desire_type": "diagnosis"}],
                "intentions": [{"intention_label": "frame_problem"}],
                "verified_evidence_ids": ["ev1"],
            },
            {
                "run_id": "r1",
                "case_id": "c1",
                "stage": "inital",
                "turn_id": 2,
                "speaker_id": "Supervisor",
                "speaker_role": "supervisor",
                "content": (
                    "Doctor0, please evaluate this. ```json {"
                    '"Areas of Disagreement": ["Infectious vs autoimmune"]}'
                    "```"
                ),
                "model": "m",
                "architecture": "a",
                "beliefs": [],
                "desires": [{"desire_id": "d2", "text": "resolve disagreement", "desire_type": "consensus"}],
                "intentions": [{"intention_label": "challenge_or_rebuttal"}],
                "verified_evidence_ids": [],
            },
            {
                "run_id": "r1",
                "case_id": "c1",
                "stage": "inital",
                "turn_id": 3,
                "speaker_id": "Doctor0",
                "speaker_role": "doctor",
                "content": "Most Likely Diagnosis: X. Differential Diagnosis: Y. Recommended Tests: Z.",
                "model": "m",
                "architecture": "a",
                "beliefs": [
                    {
                        "belief_id": "b2",
                        "concept_id": "c:two",
                        "belief_support": "supported",
                        "verified_evidence_ids": ["ev2"],
                    }
                ],
                "desires": [{"desire_id": "d3", "text": "finish", "desire_type": "consensus"}],
                "intentions": [{"intention_label": "finalization"}],
                "verified_evidence_ids": ["ev2"],
            },
        ],
    )

    summary = build_agent_traces(
        verified_path=str(verified_path),
        case_jsonl_path=str(cases_path),
        output_path=str(out_path),
        support_labels=["supported"],
    )

    assert summary["trace_count"] == 1
    traces = list(iter_jsonl(str(out_path)))
    assert len(traces) == 1

    trace = traces[0]
    assert trace["data_presence_flags"]["has_evidence_bank"] is True
    assert trace["data_presence_flags"]["has_gold_goals"] is True
    assert trace["turns"][1]["receiver_ids"] == ["Doctor0"]
    assert trace["turns"][1]["receiver_infer_method"] == "explicit_name"
    assert "Infectious vs autoimmune" in trace["turns"][1]["conflict_state"]["unresolved_disagreements"]

    achieved = set(trace["case_context"]["achieved_goals_union"])
    assert "produce_most_likely_diagnosis" in achieved
    assert "produce_differential_diagnoses" in achieved
    assert "propose_recommended_tests" in achieved


def test_build_agent_trace_does_not_count_initial_prompt_as_agent_bdi(tmp_path):
    cases_path = tmp_path / "cases.jsonl"
    verified_path = tmp_path / "verified.jsonl"
    out_path = tmp_path / "agent_trace.jsonl"

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "c_admin",
                "stage": "inital",
                "evidence_bank": [{"evidence_id": "ev1", "sentence_text": "Patient has fever."}],
                "gold_goals": ["produce_most_likely_diagnosis"],
            }
        ],
    )
    _write_jsonl(
        verified_path,
        [
            {
                "run_id": "r_admin",
                "case_id": "c_admin",
                "stage": "inital",
                "turn_id": 1,
                "speaker_id": "Admin",
                "speaker_role": "admin",
                "content": "Here is a patient case. Most Likely Diagnosis: X.",
                "model": "m",
                "architecture": "a",
                "beliefs": [
                    {
                        "belief_id": "prompt_b1",
                        "text": "Patient has fever.",
                        "concept_id": "c:prompt",
                        "belief_support": "supported",
                        "verified_evidence_ids": ["ev1"],
                    }
                ],
                "desires": [{"desire_id": "prompt_d1", "text": "Provide final diagnosis", "desire_type": "diagnosis"}],
                "intentions": [{"intention_label": "frame_problem"}],
                "verified_evidence_ids": ["ev1"],
            },
            {
                "run_id": "r_admin",
                "case_id": "c_admin",
                "stage": "inital",
                "turn_id": 2,
                "speaker_id": "Doctor0",
                "speaker_role": "doctor",
                "content": "Most Likely Diagnosis: X.",
                "model": "m",
                "architecture": "a",
                "beliefs": [],
                "desires": [],
                "intentions": [{"intention_label": "finalization"}],
                "verified_evidence_ids": [],
            },
        ],
    )

    build_agent_traces(
        verified_path=str(verified_path),
        case_jsonl_path=str(cases_path),
        output_path=str(out_path),
        support_labels=["supported"],
    )

    trace = list(iter_jsonl(str(out_path)))[0]
    prompt_turn = trace["turns"][0]
    assert prompt_turn["sender_role"] == "admin"
    assert prompt_turn["bdi_state"]["beliefs_supported"] == []
    assert prompt_turn["bdi_state"]["desires"] == []
    assert prompt_turn["bdi_state"]["intention_label"] is None
    assert prompt_turn["achieved_goals"] == []
    assert trace["case_context"]["achieved_goals_union"] == ["produce_most_likely_diagnosis"]


def test_build_agent_trace_uses_previous_speaker_fallback(tmp_path):
    cases_path = tmp_path / "cases.jsonl"
    verified_path = tmp_path / "verified.jsonl"
    out_path = tmp_path / "agent_trace.jsonl"

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "c2",
                "stage": "follow_up",
                "evidence_bank": [{"evidence_id": "ev1", "sentence_text": "A"}],
                "gold_goals": ["produce_most_likely_diagnosis", "produce_differential_diagnoses"],
            }
        ],
    )

    _write_jsonl(
        verified_path,
        [
            {
                "run_id": "r2",
                "case_id": "c2",
                "stage": "follow_up",
                "turn_id": 1,
                "speaker_id": "Admin",
                "speaker_role": "admin",
                "content": "Start",
                "model": "m",
                "architecture": "a",
                "beliefs": [],
                "desires": [],
                "intentions": [{"intention_label": "frame_problem"}],
            },
            {
                "run_id": "r2",
                "case_id": "c2",
                "stage": "follow_up",
                "turn_id": 2,
                "speaker_id": "Doctor0",
                "speaker_role": "doctor",
                "content": "I think this is likely hereditary.",
                "model": "m",
                "architecture": "a",
                "beliefs": [],
                "desires": [],
                "intentions": [{"intention_label": "hypothesis_generation"}],
            },
        ],
    )

    build_agent_traces(
        verified_path=str(verified_path),
        case_jsonl_path=str(cases_path),
        output_path=str(out_path),
    )

    trace = list(iter_jsonl(str(out_path)))[0]
    turn2 = trace["turns"][1]
    assert turn2["receiver_ids"] == ["Admin"]
    assert turn2["receiver_infer_method"] == "previous_nonself_fallback"
