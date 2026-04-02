import json

from bdi_bench.io_utils import iter_jsonl
from bdi_bench.metrics import evaluate_agent_traces


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_evaluate_agent_traces_computes_expected_metrics(tmp_path):
    traces_path = tmp_path / "traces.jsonl"
    case_out = tmp_path / "case_metrics.jsonl"
    summary_out = tmp_path / "summary.json"

    _write_jsonl(
        traces_path,
        [
            {
                "trace_id": "t1",
                "run_id": "r1",
                "case_id": "c1",
                "stage": "inital",
                "model": "m",
                "architecture": "a",
                "agents": [
                    {"agent_id": "Admin", "speaker_role": "admin", "turn_count": 1},
                    {"agent_id": "Doctor0", "speaker_role": "doctor", "turn_count": 1},
                    {"agent_id": "Supervisor", "speaker_role": "supervisor", "turn_count": 1},
                ],
                "turns": [
                    {
                        "turn_id": 1,
                        "sender_id": "Admin",
                        "sender_role": "admin",
                        "receiver_ids": ["Doctor0"],
                        "receiver_infer_method": "explicit_name",
                        "receiver_infer_confidence": 0.95,
                        "content": "start",
                        "bdi_state": {
                            "beliefs_supported": [
                                {
                                    "belief_id": "b1",
                                    "concept_id": "c1",
                                    "evidence_ids": ["e1"],
                                    "support_label": "supported",
                                }
                            ],
                            "desires": [
                                {
                                    "desire_id": "d1",
                                    "text": "diagnose",
                                    "desire_type": "diagnosis",
                                    "concept_id": "d1",
                                }
                            ],
                            "intention_label": "frame_problem",
                        },
                        "conflict_state": {"unresolved_disagreements": ["a"]},
                        "achieved_goals": [],
                    },
                    {
                        "turn_id": 2,
                        "sender_id": "Doctor0",
                        "sender_role": "doctor",
                        "receiver_ids": ["Supervisor"],
                        "receiver_infer_method": "explicit_name",
                        "receiver_infer_confidence": 0.95,
                        "content": "middle",
                        "bdi_state": {
                            "beliefs_supported": [
                                {
                                    "belief_id": "b2",
                                    "concept_id": "c2",
                                    "evidence_ids": ["e2"],
                                    "support_label": "supported",
                                }
                            ],
                            "desires": [
                                {
                                    "desire_id": "d1",
                                    "text": "diagnose",
                                    "desire_type": "diagnosis",
                                    "concept_id": "d1",
                                },
                                {
                                    "desire_id": "d2",
                                    "text": "test",
                                    "desire_type": "test",
                                    "concept_id": "d2",
                                },
                            ],
                            "intention_label": "hypothesis_generation",
                        },
                        "conflict_state": {"unresolved_disagreements": ["a", "b"]},
                        "achieved_goals": [],
                    },
                    {
                        "turn_id": 3,
                        "sender_id": "Supervisor",
                        "sender_role": "supervisor",
                        "receiver_ids": ["Doctor0"],
                        "receiver_infer_method": "explicit_name",
                        "receiver_infer_confidence": 0.95,
                        "content": "final",
                        "bdi_state": {
                            "beliefs_supported": [
                                {
                                    "belief_id": "b3",
                                    "concept_id": "c2",
                                    "evidence_ids": ["e2"],
                                    "support_label": "supported",
                                }
                            ],
                            "desires": [
                                {
                                    "desire_id": "d2",
                                    "text": "test",
                                    "desire_type": "test",
                                    "concept_id": "d2",
                                }
                            ],
                            "intention_label": "finalization",
                        },
                        "conflict_state": {"unresolved_disagreements": ["b"]},
                        "achieved_goals": [
                            "produce_most_likely_diagnosis",
                            "produce_differential_diagnoses",
                            "propose_recommended_tests",
                        ],
                    },
                ],
                "edges": [],
                "case_context": {
                    "evidence_bank_size": 3,
                    "evidence_bank_ids": ["e1", "e2", "e3"],
                    "gold_goals": [
                        "produce_most_likely_diagnosis",
                        "produce_differential_diagnoses",
                        "propose_recommended_tests",
                    ],
                    "achieved_goals_union": [
                        "produce_most_likely_diagnosis",
                        "produce_differential_diagnoses",
                        "propose_recommended_tests",
                    ],
                },
                "computability_flags": {
                    "all_16_metrics_computable": True,
                },
            }
        ],
    )

    summary = evaluate_agent_traces(
        agent_traces_path=str(traces_path),
        case_output_path=str(case_out),
        summary_output_path=str(summary_out),
    )

    assert summary["totals"]["cases"] == 1
    row = list(iter_jsonl(str(case_out)))[0]
    metrics = row["metrics"]

    assert metrics["EC"] == 0.666667
    assert metrics["BV"] == 1.0
    assert metrics["BR"] == 0.333333
    assert metrics["DC"] == 2.0
    assert metrics["DCR"] == 0.5
    assert metrics["DS"] == 0.5
    assert metrics["DD"] == 1.0
    assert metrics["GC"] == 1.0
    assert metrics["IT"] == 1.0
    assert metrics["IP"] == 1.0
    assert metrics["PSE"] == 1.0
    assert metrics["HC"] == 2.0
    assert metrics["PB"] == 1.0
    assert metrics["NAPP"] == 0.0
    assert metrics["SBO"] == 0.333333
