from bdi_bench.gt_metrics import _compute_gt_metrics


def _trace_with_turns(contents, case_context=None):
    turns = []
    for idx, content in enumerate(contents, start=1):
        turns.append(
            {
                "turn_id": idx,
                "sender_id": "Doctor0" if idx > 1 else "Admin",
                "sender_role": "doctor" if idx > 1 else "admin",
                "receiver_ids": [],
                "content": content,
                "bdi_state": {
                    "beliefs_supported": [],
                    "desires": [],
                    "intention_label": "finalization" if idx > 1 else "frame_problem",
                },
                "conflict_state": {"unresolved_disagreements": []},
                "achieved_goals": [],
            }
        )
    return {
        "trace_id": "t1",
        "run_id": "r1",
        "case_id": "c1",
        "stage": "inital",
        "model": "m",
        "architecture": "a",
        "agents": [{"agent_id": "Doctor0", "speaker_role": "doctor", "turn_count": 1}],
        "turns": turns,
        "edges": [],
        "case_context": case_context or {
            "evidence_bank_ids": [],
            "gold_goals": [],
            "achieved_goals_union": [],
        },
        "data_presence_flags": {},
    }


def _comparison(ground_truth):
    return {
        "ground_truth": ground_truth,
        "gt_belief_count": 0,
        "agent_belief_count": 0,
        "gt_desire_count": 0,
        "agent_desire_count": 0,
        "metrics": {"BC": 0.0, "BD": 0.0, "BF": 1.0},
    }


def test_dc_acc_matches_markdown_final_diagnosis():
    row = _compute_gt_metrics(
        _trace_with_turns(
            [
                "Please diagnose.",
                "**Final Diagnosis:** Kikuchi-Fujimoto disease",
            ]
        ),
        _comparison("Kikuchi-Fujimoto disease"),
    )

    assert row["metrics"]["DC_acc"] == 1.0
    assert row["diagnosis_evaluation"]["final_diagnosis_candidate"] == (
        "Kikuchi-Fujimoto disease"
    )
    assert row["diagnosis_evaluation"]["match_method"] == "exact"


def test_dc_acc_matches_fenced_json_most_likely_diagnosis():
    row = _compute_gt_metrics(
        _trace_with_turns(
            [
                "Please diagnose.",
                """```json
{
  "Most Likely Diagnosis": "Fetal valproate syndrome with neonatal features",
  "Differential Diagnosis": ["other"]
}
```""",
            ]
        ),
        _comparison("Fetal valproate syndrome"),
    )

    assert row["metrics"]["DC_acc"] == 1.0
    assert row["diagnosis_evaluation"]["match_method"] == "substring"


def test_dc_acc_uses_semantic_diagnosis_score_from_comparison():
    row = _compute_gt_metrics(
        _trace_with_turns(
            [
                "Please diagnose.",
                """```json
{
  "Most Likely Diagnosis": "Retinal hemangioblastomas suspicious for VHL disease"
}
```""",
            ]
        ),
        {
            **_comparison("Von Hippel-Lindau disease"),
            "diagnosis_comparison": {
                "ground_truth": "Von Hippel-Lindau disease",
                "final_diagnosis_candidate": "Retinal hemangioblastomas suspicious for VHL disease",
                "candidate_source": "turn:2:json:Most Likely Diagnosis",
                "match_score": 4,
                "match_method": "llm_semantic_pool",
                "matched": True,
                "l3_calls": 1,
            },
        },
    )

    assert row["metrics"]["DC_acc"] == 0.8
    assert row["diagnosis_evaluation"]["match_method"] == "llm_semantic_pool"
    assert row["diagnosis_evaluation"]["match_score"] == 4


def test_dc_acc_ignores_repeated_suffix_in_ground_truth_label():
    row = _compute_gt_metrics(
        _trace_with_turns(
            [
                "Please diagnose.",
                "**Most Likely Diagnosis:** Severe pulmonary hypertension due to Scimitar Syndrome.",
            ]
        ),
        _comparison("Scimitar Syndrome(repeated)"),
    )

    assert row["metrics"]["DC_acc"] == 1.0
    assert row["diagnosis_evaluation"]["match_method"] == "substring"


def test_dc_acc_does_not_use_achieved_goal_ids_as_diagnosis():
    row = _compute_gt_metrics(
        _trace_with_turns(
            ["Please diagnose.", "No final diagnosis is stated."],
            case_context={
                "evidence_bank_ids": [],
                "gold_goals": ["produce_most_likely_diagnosis"],
                "achieved_goals_union": ["produce_most_likely_diagnosis"],
            },
        ),
        _comparison("produce_most_likely_diagnosis"),
    )

    assert row["metrics"]["DC_acc"] == 0.0
    assert row["diagnosis_evaluation"]["final_diagnosis_candidate"] == ""
    assert row["diagnosis_evaluation"]["candidate_source"] == ""


def test_dc_acc_returns_empty_audit_when_no_final_diagnosis_text():
    row = _compute_gt_metrics(
        _trace_with_turns(["Please diagnose.", "We should keep discussing."]),
        _comparison("Kikuchi-Fujimoto disease"),
    )

    assert row["metrics"]["DC_acc"] == 0.0
    assert row["diagnosis_evaluation"] == {
        "ground_truth": "Kikuchi-Fujimoto disease",
        "final_diagnosis_candidate": "",
        "candidate_source": "",
        "match_method": "missing_candidate",
        "match_score": 0,
    }
