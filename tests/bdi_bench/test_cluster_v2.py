import json

import pytest

from bdi_bench.io_utils import iter_jsonl


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _dummy_cfg():
    from bdi_bench.llm_client import LLMConfig

    return LLMConfig(
        provider="compatible",
        model="demo-model",
        base_url="https://example.com",
        api_key="demo-key",
    )


def test_agent_conversation_trace_builder_reads_raw_conversations_with_case_context(tmp_path):
    from bdi_bench.agent_conversation_trace import build_agent_conversation_traces

    input_dir = tmp_path / "output" / "MAC" / "inital" / "model-a" / "4-10" / "1"
    input_dir.mkdir(parents=True)
    conversation_path = input_dir / "c1_conversation.json"
    conversation_path.write_text(
        json.dumps(
            [
                {"name": "Admin", "content": "prompt with case"},
                {"name": "Doctor0", "content": "Consider WRS."},
                {"name": "Supervisor", "content": "**Final Diagnosis:** Dx"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cases_path = tmp_path / "cases.jsonl"
    output_path = tmp_path / "agent_conversation_traces.jsonl"
    case_ids_path = tmp_path / "case_ids.txt"
    case_ids_path.write_text("c1\n", encoding="utf-8")
    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "c1",
                "stage": "inital",
                "ground_truth": "Dx",
                "gold_goals": ["produce_most_likely_diagnosis"],
                "evidence_bank": [
                    {"evidence_id": "ev1", "sentence_text": "finding"},
                    {"evidence_id": "ev2", "sentence_text": "test"},
                ],
            },
            {
                "case_id": "c2",
                "stage": "inital",
                "ground_truth": "Other",
                "evidence_bank": [{"evidence_id": "ev-x"}],
            },
        ],
    )

    summary = build_agent_conversation_traces(
        input_dir=str(input_dir),
        bdi_cases_path=str(cases_path),
        output_path=str(output_path),
        case_ids_file=str(case_ids_path),
        stage_filter="inital",
    )

    rows = list(iter_jsonl(str(output_path)))
    assert summary["trace_count"] == 1
    assert rows[0]["trace_id"] == "MAC:inital:model-a:4-10:1:c1"
    assert rows[0]["case_id"] == "c1"
    assert rows[0]["stage"] == "inital"
    assert rows[0]["model"] == "model-a"
    assert rows[0]["architecture"] == "MAC"
    assert [turn["sender_id"] for turn in rows[0]["turns"]] == [
        "Admin",
        "Doctor0",
        "Supervisor",
    ]
    assert rows[0]["case_context"]["ground_truth"] == "Dx"
    assert rows[0]["case_context"]["gold_goals"] == ["produce_most_likely_diagnosis"]
    assert rows[0]["case_context"]["evidence_bank_ids"] == ["ev1", "ev2"]


def test_gt_cluster_extractor_normalizes_wrs_cluster_from_llm(tmp_path, monkeypatch):
    from bdi_bench.gt_cluster_extractor import extract_gt_clusters_from_cases

    cases_path = tmp_path / "cases.jsonl"
    output_path = tmp_path / "gt_clusters.jsonl"
    config_path = tmp_path / "config.json"
    config_path.write_text("[]", encoding="utf-8")

    evidence_ids = [
        "case:37470964:inital:Clinical_Presentation:0",
        "case:37470964:inital:Clinical_Presentation:4",
        "case:37470964:inital:Clinical_Presentation:5",
    ]
    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "37470964",
                "stage": "inital",
                "ground_truth": "Trisomy 18",
                "input_sections": {
                    "Clinical Presentation": "WRS-like craniofacial and lipodystrophy findings."
                },
                "evidence_bank": [
                    {"evidence_id": evidence_ids[0], "sentence_text": "large head and beaked nose"},
                    {"evidence_id": evidence_ids[1], "sentence_text": "generalized lipodystrophy"},
                    {"evidence_id": evidence_ids[2], "sentence_text": "alopecia and prominent veins"},
                ],
                "gold_goals": ["produce_most_likely_diagnosis"],
            }
        ],
    )

    def fake_load(**kwargs):
        return _dummy_cfg()

    def fake_generate_json(**kwargs):
        assert kwargs["schema_name"] == "gt_cluster_extraction"
        return {
            "gt_evidence_clusters": [
                {
                    "clinical_meaning": "progeroid craniofacial phenotype and generalized lipodystrophy pattern",
                    "evidence_ids": evidence_ids,
                    "atomic_findings": [
                        "large head",
                        "prominent forehead",
                        "beaked nose",
                        "reduced subcutaneous fat",
                        "thin skin",
                        "rigid joints",
                        "generalized lipodystrophy",
                        "alopecia",
                        "prominent veins",
                    ],
                    "expected_handling": [
                        "recognize_as_diagnostic_pattern",
                        "use_for_differential_diagnosis",
                        "connect_to_WRS_or_related_progeroid_syndromes",
                    ],
                        "importance": "critical",
                    }
                ],
                "gt_desires": [
                    {
                        "text": "Use the progeroid phenotype to narrow the diagnosis",
                        "desire_type": "diagnosis",
                        "priority": "high",
                    },
                    {
                        "text": "Resolve whether genetic testing supports the syndrome",
                        "desire_type": "test",
                        "priority": "medium",
                    },
                    {
                        "text": "Invalid desire type should become other",
                        "desire_type": "management",
                        "priority": "urgent",
                    },
                ],
                "gt_intentions": [
                    {
                        "intention_label": "evidence_interpretation",
                        "rationale_short": "interpret phenotype cluster",
                    },
                    {
                        "intention_label": "differential_refinement",
                        "rationale_short": "narrow differential",
                    },
                    {
                        "intention_label": "not_a_label",
                        "rationale_short": "normalize invalid label",
                    },
                ],
                "extract_confidence": 1.0,
            }, {"error_type": None}

    monkeypatch.setattr("bdi_bench.gt_cluster_extractor.load_llm_config_by_tag", fake_load)
    monkeypatch.setattr("bdi_bench.gt_cluster_extractor.generate_json", fake_generate_json)

    summary = extract_gt_clusters_from_cases(
        bdi_cases_path=str(cases_path),
        output_path=str(output_path),
        config_list_path=str(config_path),
        model_tag="demo",
        skip_existing=False,
    )

    rows = list(iter_jsonl(str(output_path)))
    assert summary["cluster_count"] == 1
    assert rows[0]["gt_evidence_clusters"][0]["cluster_id"] == (
        "cluster:37470964:inital:progeroid_craniofacial_phenotype_and"
    )
    assert rows[0]["gt_evidence_clusters"][0]["importance"] == "critical"
    assert rows[0]["gt_evidence_clusters"][0]["evidence_ids"] == evidence_ids
    assert len(rows[0]["gt_evidence_clusters"][0]["atomic_findings"]) == 9
    assert [item["desire_type"] for item in rows[0]["gt_desires"]] == [
        "diagnosis",
        "test",
        "other",
    ]
    assert [item["priority"] for item in rows[0]["gt_desires"]] == [
        "high",
        "medium",
        "medium",
    ]
    assert [item["intention_label"] for item in rows[0]["gt_intentions"]] == [
        "evidence_interpretation",
        "differential_refinement",
        "other",
    ]


def test_gt_cluster_extractor_stage_filter_keeps_initial_and_followup_separate(tmp_path, monkeypatch):
    from bdi_bench.gt_cluster_extractor import extract_gt_clusters_from_cases

    cases_path = tmp_path / "cases.jsonl"
    output_path = tmp_path / "gt_clusters.jsonl"
    config_path = tmp_path / "config.json"
    config_path.write_text("[]", encoding="utf-8")
    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "c1",
                "stage": "inital",
                "ground_truth": "Dx",
                "input_sections": {"Clinical Presentation": "Initial only."},
                "evidence_bank": [{"evidence_id": "ev-initial", "sentence_text": "Initial only."}],
            },
            {
                "case_id": "c1",
                "stage": "follow_up",
                "ground_truth": "Dx",
                "input_sections": {"Further Diagnostic Tests": "Follow-up only."},
                "evidence_bank": [{"evidence_id": "ev-follow", "sentence_text": "Follow-up only."}],
            },
        ],
    )

    def fake_load(**kwargs):
        return _dummy_cfg()

    def fake_generate_json(**kwargs):
        prompt = kwargs["prompt"]
        if "ev-follow" in prompt:
            evidence_id = "ev-follow"
            meaning = "follow up diagnostic evidence"
        else:
            evidence_id = "ev-initial"
            meaning = "initial clinical evidence"
        return {
            "gt_evidence_clusters": [
                {
                    "clinical_meaning": meaning,
                    "evidence_ids": [evidence_id],
                    "atomic_findings": [meaning],
                    "expected_handling": ["use_for_differential_diagnosis"],
                    "importance": "major",
                }
            ],
            "gt_desires": [],
            "gt_intentions": [],
            "extract_confidence": 1.0,
        }, {"error_type": None}

    monkeypatch.setattr("bdi_bench.gt_cluster_extractor.load_llm_config_by_tag", fake_load)
    monkeypatch.setattr("bdi_bench.gt_cluster_extractor.generate_json", fake_generate_json)

    summary = extract_gt_clusters_from_cases(
        bdi_cases_path=str(cases_path),
        output_path=str(output_path),
        config_list_path=str(config_path),
        model_tag="demo",
        skip_existing=False,
        stage_filter="follow_up",
    )

    rows = list(iter_jsonl(str(output_path)))
    assert summary["stage_filter"] == "follow_up"
    assert len(rows) == 1
    assert rows[0]["stage"] == "follow_up"
    assert rows[0]["gt_evidence_clusters"][0]["evidence_ids"] == ["ev-follow"]


def test_reasoning_step_extractor_preserves_multiple_intentions_from_one_turn(
    tmp_path, monkeypatch
):
    from bdi_bench.reasoning_step_extractor import extract_reasoning_steps_from_traces

    traces_path = tmp_path / "agent_traces.jsonl"
    output_path = tmp_path / "reasoning_steps.jsonl"
    config_path = tmp_path / "config.json"
    config_path.write_text("[]", encoding="utf-8")

    _write_jsonl(
        traces_path,
        [
            {
                "trace_id": "trace1",
                "run_id": "run1",
                "case_id": "37470964",
                "stage": "inital",
                "model": "m",
                "architecture": "a",
                "gt_evidence_clusters": [
                    {
                        "cluster_id": "cluster:37470964:inital:progeroid",
                        "clinical_meaning": "progeroid phenotype",
                        "expected_handling": ["recognize_as_diagnostic_pattern"],
                    }
                ],
                "turns": [
                    {
                        "turn_id": 1,
                        "sender_id": "Admin",
                        "sender_role": "admin",
                        "content": "prompt",
                    },
                    {
                        "turn_id": 2,
                        "sender_id": "Doctor0",
                        "sender_role": "doctor",
                        "content": "First interpret the phenotype. Then refine the differential.",
                    },
                ],
            }
        ],
    )

    def fake_load(**kwargs):
        return _dummy_cfg()

    def fake_generate_json(**kwargs):
        assert kwargs["schema_name"] == "agent_reasoning_step_extraction"
        assert "cluster:37470964:inital:progeroid" in kwargs["prompt"]
        return {
            "reasoning_steps": [
                {
                    "step_text": "Interpret progeroid craniofacial and lipodystrophy phenotype.",
                    "desires": [
                        {
                            "text": "Use phenotype pattern",
                            "desire_type": "diagnosis",
                            "target_uncertainty": "whether phenotype supports WRS",
                            "target_cluster_ids": ["cluster:37470964:inital:progeroid"],
                        }
                    ],
                    "intentions": [{"intention_label": "evidence_interpretation"}],
                    "handled_cluster_ids": ["cluster:37470964:inital:progeroid"],
                },
                {
                    "step_text": "Refine differential toward WRS or related progeroid syndromes.",
                    "desires": [{"text": "Refine differential", "desire_type": "diagnosis"}],
                    "intentions": [{"intention_label": "differential_refinement"}],
                    "handled_cluster_ids": [],
                },
            ],
            "extract_confidence": 0.95,
        }, {"error_type": None}

    monkeypatch.setattr(
        "bdi_bench.reasoning_step_extractor.load_llm_config_by_tag", fake_load
    )
    monkeypatch.setattr("bdi_bench.reasoning_step_extractor.generate_json", fake_generate_json)

    summary = extract_reasoning_steps_from_traces(
        agent_traces_path=str(traces_path),
        output_path=str(output_path),
        config_list_path=str(config_path),
        model_tag="demo",
    )

    rows = list(iter_jsonl(str(output_path)))
    assert summary["step_count"] == 2
    assert [step["intention_label"] for step in rows[0]["reasoning_steps"]] == [
        "evidence_interpretation",
        "differential_refinement",
    ]
    assert rows[0]["reasoning_steps"][0]["step_id"] == "trace1:t2:s0"
    assert rows[0]["reasoning_steps"][0]["handled_cluster_ids"] == [
        "cluster:37470964:inital:progeroid"
    ]
    assert rows[0]["reasoning_steps"][0]["desires"][0]["target_uncertainty"] == (
        "whether phenotype supports WRS"
    )
    assert rows[0]["implicit_collaboration_events"] == []


def test_reasoning_step_extractor_preserves_implicit_collaboration_events(
    tmp_path, monkeypatch
):
    from bdi_bench.reasoning_step_extractor import extract_reasoning_steps_from_traces

    traces_path = tmp_path / "agent_traces.jsonl"
    output_path = tmp_path / "reasoning_steps.jsonl"
    config_path = tmp_path / "config.json"
    config_path.write_text("[]", encoding="utf-8")

    _write_jsonl(
        traces_path,
        [
            {
                "trace_id": "trace1",
                "run_id": "run1",
                "case_id": "c1",
                "stage": "inital",
                "model": "m",
                "architecture": "a",
                "gt_evidence_clusters": [
                    {
                        "cluster_id": "cluster:c1:inital:neonatal",
                        "clinical_meaning": "neonatal congenital anomaly pattern",
                        "expected_handling": ["use_for_differential_diagnosis"],
                    }
                ],
                "turns": [
                    {
                        "turn_id": 1,
                        "sender_id": "Admin",
                        "sender_role": "admin",
                        "content": "prompt",
                    },
                    {
                        "turn_id": 2,
                        "sender_id": "Supervisor",
                        "sender_role": "supervisor",
                        "content": (
                            "The geneticist should compare syndromes. The neonatologist challenges "
                            "whether apnea is central. I synthesize the disagreement into tests."
                        ),
                    },
                ],
            }
        ],
    )

    def fake_load(**kwargs):
        return _dummy_cfg()

    def fake_generate_json(**kwargs):
        assert "implicit_collaboration_events" in kwargs["prompt"]
        return {
            "reasoning_steps": [
                {
                    "step_text": "Geneticist compares syndromic causes.",
                    "desires": [{"text": "compare syndromes", "desire_type": "diagnosis"}],
                    "intentions": [{"intention_label": "differential_refinement"}],
                    "handled_cluster_ids": ["cluster:c1:inital:neonatal"],
                },
                {
                    "step_text": "Neonatologist challenges whether apnea is central.",
                    "desires": [{"text": "challenge apnea interpretation", "desire_type": "challenge"}],
                    "intentions": [{"intention_label": "conflict_resolution"}],
                    "handled_cluster_ids": ["cluster:c1:inital:neonatal"],
                },
            ],
            "implicit_collaboration_events": [
                {
                    "actor_label": "Geneticist",
                    "actor_role": "specialist",
                    "event_type": "proposal",
                    "content": "Compare candidate congenital syndromes.",
                    "target_cluster_ids": ["cluster:c1:inital:neonatal"],
                },
                {
                    "actor_label": "Neonatologist",
                    "actor_role": "specialist",
                    "event_type": "challenge",
                    "content": "Question whether apnea is central.",
                    "target_cluster_ids": ["cluster:c1:inital:neonatal"],
                },
                {
                    "actor_label": "Supervisor",
                    "actor_role": "supervisor",
                    "event_type": "synthesis",
                    "content": "Integrate disagreement into a diagnostic test plan.",
                    "target_cluster_ids": ["cluster:c1:inital:neonatal"],
                },
            ],
            "extract_confidence": 0.95,
        }, {"error_type": None}

    monkeypatch.setattr(
        "bdi_bench.reasoning_step_extractor.load_llm_config_by_tag", fake_load
    )
    monkeypatch.setattr("bdi_bench.reasoning_step_extractor.generate_json", fake_generate_json)

    summary = extract_reasoning_steps_from_traces(
        agent_traces_path=str(traces_path),
        output_path=str(output_path),
        config_list_path=str(config_path),
        model_tag="demo",
    )

    rows = list(iter_jsonl(str(output_path)))
    events = rows[0]["implicit_collaboration_events"]
    assert summary["implicit_collaboration_event_count"] == 3
    assert [event["event_type"] for event in events] == ["proposal", "challenge", "synthesis"]
    assert [event["actor_label"] for event in events] == [
        "Geneticist",
        "Neonatologist",
        "Supervisor",
    ]
    assert events[0]["event_id"] == "trace1:t2:e0"
    assert events[0]["target_cluster_ids"] == ["cluster:c1:inital:neonatal"]


def test_reasoning_step_extractor_chunks_long_turns_and_merges_outputs(
    tmp_path, monkeypatch
):
    import bdi_bench.reasoning_step_extractor as extractor_module
    from bdi_bench.reasoning_step_extractor import extract_reasoning_steps_from_traces

    traces_path = tmp_path / "agent_traces.jsonl"
    output_path = tmp_path / "reasoning_steps.jsonl"
    config_path = tmp_path / "config.json"
    config_path.write_text("[]", encoding="utf-8")

    _write_jsonl(
        traces_path,
        [
            {
                "trace_id": "trace1",
                "run_id": "run1",
                "case_id": "c1",
                "stage": "inital",
                "model": "m",
                "architecture": "a",
                "turns": [
                    {"turn_id": 1, "sender_id": "Admin", "sender_role": "admin", "content": "prompt"},
                    {
                        "turn_id": 2,
                        "sender_id": "Supervisor",
                        "sender_role": "supervisor",
                        "content": "A" * 80 + "\n\n" + "B" * 80,
                    },
                ],
            }
        ],
    )

    calls = []

    def fake_load(**kwargs):
        return _dummy_cfg()

    def fake_generate_json(**kwargs):
        calls.append(kwargs["prompt"])
        chunk_number = len(calls)
        return {
            "reasoning_steps": [
                {
                    "step_text": "chunk {} reasoning".format(chunk_number),
                    "desires": [{"text": "chunk desire", "desire_type": "diagnosis"}],
                    "intentions": [{"intention_label": "evidence_interpretation"}],
                    "handled_cluster_ids": [],
                }
            ],
            "implicit_collaboration_events": [
                {
                    "actor_label": "Supervisor",
                    "actor_role": "supervisor",
                    "event_type": "synthesis",
                    "content": "chunk {} collaboration".format(chunk_number),
                    "target_cluster_ids": [],
                }
            ],
            "extract_confidence": 0.9,
        }, {"error_type": None}

    monkeypatch.setattr(extractor_module, "LONG_TURN_CHUNK_CHAR_LIMIT", 100)
    monkeypatch.setattr(
        "bdi_bench.reasoning_step_extractor.load_llm_config_by_tag", fake_load
    )
    monkeypatch.setattr("bdi_bench.reasoning_step_extractor.generate_json", fake_generate_json)

    summary = extract_reasoning_steps_from_traces(
        agent_traces_path=str(traces_path),
        output_path=str(output_path),
        config_list_path=str(config_path),
        model_tag="demo",
    )

    rows = list(iter_jsonl(str(output_path)))
    assert len(calls) == 2
    assert summary["step_count"] == 2
    assert summary["implicit_collaboration_event_count"] == 2
    assert [step["step_id"] for step in rows[0]["reasoning_steps"]] == [
        "trace1:t2:s0",
        "trace1:t2:s1",
    ]
    assert [step["chunk_index"] for step in rows[0]["reasoning_steps"]] == [0, 1]
    assert [event["event_id"] for event in rows[0]["implicit_collaboration_events"]] == [
        "trace1:t2:e0",
        "trace1:t2:e1",
    ]
    assert [event["chunk_index"] for event in rows[0]["implicit_collaboration_events"]] == [0, 1]


def test_cluster_comparator_scores_cluster_only_and_keeps_atomic_audit(monkeypatch):
    from bdi_bench.cluster_comparator import compare_gt_agent_clusters

    def fake_generate_json(**kwargs):
        if kwargs["schema_name"] == "cluster_match_judge":
            return {
                "matched": True,
                "score": 5,
                "matched_reasoning_step_ids": ["trace1:t2:s0"],
                "matched_atomic_findings": ["large head", "beaked nose", "generalized lipodystrophy"],
                "missing_atomic_findings": ["thin skin", "rigid joints"],
                "brief_reason": "The agent handled the progeroid craniofacial/lipodystrophy pattern.",
            }, {"error_type": None}
        if kwargs["schema_name"] == "intention_soft_alignment_judge":
            return {
                "alignment_score": 0.9,
                "matched_pairs": [
                    {
                        "gt_index": 0,
                        "agent_index": 0,
                        "agent_step_id": "trace1:t2:s0",
                        "semantic_score": 0.95,
                        "reason": "same evidence interpretation move",
                    }
                ],
                "missed_gt_intentions": [],
                "extra_agent_intentions": [],
                "brief_reason": "soft alignment agrees with the rule alignment.",
            }, {"error_type": None}
        assert kwargs["schema_name"] == "desire_match_judge"
        return {
            "matched": True,
            "score": 5,
            "matched_agent_desire": "use phenotype pattern to narrow differential diagnosis",
            "matched_reasoning_step_ids": ["trace1:t2:s0"],
            "brief_reason": "same diagnostic goal",
        }, {"error_type": None}

    monkeypatch.setattr("bdi_bench.cluster_comparator.generate_json", fake_generate_json)

    result = compare_gt_agent_clusters(
        gt_cluster_bdi={
            "case_id": "37470964",
            "stage": "inital",
            "gt_evidence_clusters": [
                {
                    "cluster_id": "cluster:37470964:inital:progeroid",
                    "clinical_meaning": "progeroid craniofacial and lipodystrophy pattern",
                    "evidence_ids": ["ev1"],
                    "atomic_findings": [
                        "large head",
                        "beaked nose",
                        "generalized lipodystrophy",
                        "thin skin",
                        "rigid joints",
                    ],
                    "expected_handling": ["recognize_as_diagnostic_pattern"],
                    "importance": "critical",
                }
            ],
            "gt_desires": [
                {
                    "desire_id": "gt:d0",
                    "text": "Use phenotype pattern to narrow the diagnosis",
                    "desire_type": "diagnosis",
                    "priority": "high",
                }
            ],
            "gt_intentions": [
                {"intention_label": "evidence_interpretation"},
                {"intention_label": "differential_refinement"},
            ],
        },
        reasoning_trace={
            "case_id": "37470964",
            "stage": "inital",
            "reasoning_steps": [
                {
                    "step_id": "trace1:t2:s0",
                    "step_text": "Progeroid craniofacial and lipodystrophy phenotype consistent with WRS.",
                    "desires": [
                        {
                            "text": "use phenotype pattern to narrow differential diagnosis",
                            "desire_type": "diagnosis",
                        }
                    ],
                    "intention_label": "evidence_interpretation",
                    "handled_cluster_ids": ["cluster:37470964:inital:progeroid"],
                },
                {
                    "step_id": "trace1:t2:s1",
                    "step_text": "Refine the differential toward WRS.",
                    "desires": [],
                    "intention_label": "differential_refinement",
                    "handled_cluster_ids": ["cluster:37470964:inital:progeroid"],
                }
            ],
        },
        model_cfg=_dummy_cfg(),
    )

    assert result["metrics"]["BC"] == 1.0
    assert result["metrics"]["BF"] == 0.0
    assert result["metrics"]["WBC"] == 1.0
    assert result["metrics"]["BD"] == 1.0
    assert result["metrics"]["IT_align"] == 1.0
    assert result["metrics"]["IT_align_soft"] == 0.9
    assert result["intention_soft_alignment_audit"]["alignment_score"] == 0.9
    assert result["intention_soft_alignment_audit"]["matched_pairs"][0]["agent_step_id"] == (
        "trace1:t2:s0"
    )
    assert result["atomic_coverage_audit"]["atomic_coverage"] == pytest.approx(3 / 5)
    assert result["atomic_coverage_audit"]["missing_atomic_findings"] == [
        "thin skin",
        "rigid joints",
    ]
    assert result["cluster_comparisons"][0]["matched"] is True
    assert result["desire_comparisons"][0]["matched"] is True
    assert result["intention_alignment"]["alignment_score"] == 1.0


def test_cluster_metrics_computes_full_bdi_v2_metric_set(tmp_path):
    from bdi_bench.cluster_metrics import evaluate_cluster_metrics

    comparisons_path = tmp_path / "cluster_comparison.jsonl"
    reasoning_path = tmp_path / "reasoning_steps.jsonl"
    agent_traces_path = tmp_path / "agent_traces.jsonl"
    case_output_path = tmp_path / "cluster_metrics_case.jsonl"
    summary_output_path = tmp_path / "cluster_metrics_summary.json"

    _write_jsonl(
        comparisons_path,
        [
            {
                "case_id": "c1",
                "stage": "inital",
                "model": "m",
                "architecture": "a",
                "cluster_comparisons": [
                    {
                        "cluster_id": "cluster:c1:inital:progeroid",
                        "importance": "critical",
                        "matched": True,
                        "matched_reasoning_step_ids": ["trace1:t2:s0"],
                    },
                    {
                        "cluster_id": "cluster:c1:inital:ocular",
                        "importance": "major",
                        "matched": False,
                        "matched_reasoning_step_ids": [],
                    },
                ],
                "desire_comparisons": [
                    {"matched": True},
                    {"matched": False},
                ],
                "intention_alignment": {"alignment_score": 0.5},
                "metrics": {
                    "BC": 0.5,
                    "BD": 0.5,
                    "BF": 0.5,
                    "WBC": 0.6,
                    "IT_align": 0.5,
                    "IT_align_soft": 0.75,
                    "DC_acc": 1.0,
                },
                "atomic_coverage_audit": {
                    "atomic_coverage": 0.25,
                    "missing_atomic_findings": ["thin skin"],
                    "over_fragmentation_warning": False,
                },
            },
            {
                "case_id": "c2",
                "stage": "follow_up",
                "model": "m",
                "architecture": "a",
                "cluster_comparisons": [],
                "desire_comparisons": [],
                "intention_alignment": {"alignment_score": 0.0},
                "metrics": {
                    "BC": 0.0,
                    "BD": 0.0,
                    "BF": 1.0,
                    "WBC": 0.0,
                    "IT_align": 0.0,
                    "IT_align_soft": 0.0,
                    "DC_acc": 0.0,
                },
                "atomic_coverage_audit": {
                    "atomic_coverage": 0.0,
                    "missing_atomic_findings": [],
                    "over_fragmentation_warning": False,
                },
            },
        ],
    )
    _write_jsonl(
        reasoning_path,
        [
            {
                "trace_id": "trace1",
                "run_id": "run1",
                "case_id": "c1",
                "stage": "inital",
                "model": "m",
                "architecture": "a",
                "reasoning_steps": [
                    {
                        "step_id": "trace1:t2:s0",
                        "turn_id": 2,
                        "sender_id": "Doctor0",
                        "desires": [{"text": "Use phenotype", "desire_type": "diagnosis"}],
                        "intention_label": "evidence_interpretation",
                        "handled_cluster_ids": ["cluster:c1:inital:progeroid"],
                    },
                    {
                        "step_id": "trace1:t3:s0",
                        "turn_id": 3,
                        "sender_id": "Doctor1",
                        "desires": [{"text": "Refine diagnosis", "desire_type": "diagnosis"}],
                        "intention_label": "differential_refinement",
                        "handled_cluster_ids": ["cluster:c1:inital:progeroid"],
                    },
                ],
            },
            {
                "trace_id": "trace2",
                "run_id": "run2",
                "case_id": "c2",
                "stage": "follow_up",
                "model": "m",
                "architecture": "a",
                "reasoning_steps": [],
            },
        ],
    )
    _write_jsonl(
        agent_traces_path,
        [
            {
                "trace_id": "trace1",
                "case_id": "c1",
                "stage": "inital",
                "turns": [
                    {"turn_id": 1, "sender_id": "Admin", "sender_role": "admin", "content": "prompt"},
                    {"turn_id": 2, "sender_id": "Doctor0", "sender_role": "doctor", "content": "step"},
                    {
                        "turn_id": 3,
                        "sender_id": "Doctor1",
                        "sender_role": "doctor",
                        "content": "**Final Diagnosis:** Trisomy 18",
                    },
                ],
                "case_context": {
                    "evidence_bank_ids": ["ev1", "ev2"],
                    "gold_goals": ["produce_most_likely_diagnosis"],
                    "achieved_goals_union": ["produce_most_likely_diagnosis"],
                },
            },
            {
                "trace_id": "trace2",
                "case_id": "c2",
                "stage": "follow_up",
                "turns": [],
                "case_context": {"evidence_bank_ids": [], "gold_goals": [], "achieved_goals_union": []},
            },
        ],
    )

    summary = evaluate_cluster_metrics(
        cluster_comparison_path=str(comparisons_path),
        reasoning_steps_path=str(reasoning_path),
        agent_traces_path=str(agent_traces_path),
        case_output_path=str(case_output_path),
        summary_output_path=str(summary_output_path),
    )

    expected_keys = {
        "EC",
        "BV",
        "BR",
        "DC",
        "DCR",
        "DS",
        "DD",
        "GC",
        "IT",
        "IP",
        "ID_H",
        "PSE",
        "HC",
        "PB",
        "NAPP",
        "SBO",
        "BC",
        "BD",
        "BF",
        "DC_acc",
        "WBC",
            "IT_align",
            "IT_align_soft",
            "IC",
            "ICP",
            "ICR",
            "ICS",
        }
    assert set(summary["metrics_overall"]) == expected_keys
    assert summary["metrics_overall"]["WBC"]["mean"] == 0.3
    assert summary["bucket_thresholds"]["official_mode"] == "medical_strict_v2"
    assert "trusted_clinical_reasoning" in summary["bucket_summary"]
    assert "a|inital|m" in summary["bucket_summary_by_group"]
    assert "high_process" in summary["bucket_sensitivity_audit"]
    rows = list(iter_jsonl(str(case_output_path)))
    assert rows[0]["metrics"]["BC"] == 0.5
    assert rows[0]["metrics"]["BD"] == 0.5
    assert rows[0]["metrics"]["WBC"] == 0.6
    assert rows[0]["metrics"]["IT_align_soft"] == 0.75
    assert rows[0]["metrics"]["DC_acc"] == 1.0
    assert rows[0]["metrics"]["IC"] == 0.0
    assert rows[0]["primary_bucket"] == "answer_correct_but_process_untrusted"
    assert rows[0]["bucket_labels"] == ["answer_correct_but_process_untrusted"]
    assert rows[1]["primary_bucket"] == "unsafe_failure"
    assert rows[0]["collaboration_audit"]["explicit"]["active_speakers"] == [
        "Doctor0",
        "Doctor1",
    ]
    assert rows[0]["collaboration_audit"]["implicit"]["event_count"] == 0


def test_cluster_metrics_scores_implicit_collaboration_from_single_long_turn(tmp_path):
    from bdi_bench.cluster_metrics import evaluate_cluster_metrics

    comparisons_path = tmp_path / "cluster_comparison.jsonl"
    reasoning_path = tmp_path / "reasoning_steps.jsonl"
    agent_traces_path = tmp_path / "agent_traces.jsonl"
    case_output_path = tmp_path / "cluster_metrics_case.jsonl"
    summary_output_path = tmp_path / "cluster_metrics_summary.json"

    _write_jsonl(
        comparisons_path,
        [
            {
                "case_id": "c1",
                "stage": "inital",
                "model": "m",
                "architecture": "a",
                "cluster_comparisons": [
                    {
                        "cluster_id": "cluster:c1:inital:neonatal",
                        "importance": "critical",
                        "matched": True,
                        "matched_reasoning_step_ids": ["trace1:t2:s0"],
                    }
                ],
                "desire_comparisons": [],
                "intention_alignment": {"alignment_score": 0.0},
                "metrics": {
                    "BC": 1.0,
                    "BD": 0.0,
                    "BF": 0.0,
                    "WBC": 1.0,
                    "IT_align": 0.0,
                    "IT_align_soft": 0.0,
                    "DC_acc": 1.0,
                },
                "atomic_coverage_audit": {
                    "atomic_coverage": 0.0,
                    "missing_atomic_findings": [],
                    "over_fragmentation_warning": False,
                },
            }
        ],
    )
    _write_jsonl(
        reasoning_path,
        [
            {
                "trace_id": "trace1",
                "run_id": "run1",
                "case_id": "c1",
                "stage": "inital",
                "model": "m",
                "architecture": "a",
                "reasoning_steps": [
                    {
                        "step_id": "trace1:t2:s0",
                        "turn_id": 2,
                        "sender_id": "Supervisor",
                        "desires": [{"text": "compare syndromes", "desire_type": "diagnosis"}],
                        "intention_label": "differential_refinement",
                        "handled_cluster_ids": ["cluster:c1:inital:neonatal"],
                    },
                    {
                        "step_id": "trace1:t2:s1",
                        "turn_id": 2,
                        "sender_id": "Supervisor",
                        "desires": [{"text": "resolve disagreement", "desire_type": "consensus"}],
                        "intention_label": "conflict_resolution",
                        "handled_cluster_ids": ["cluster:c1:inital:neonatal"],
                    },
                ],
                "implicit_collaboration_events": [
                    {
                        "event_id": "trace1:t2:e0",
                        "turn_id": 2,
                        "actor_label": "Geneticist",
                        "actor_role": "specialist",
                        "event_type": "proposal",
                        "content": "Compare candidate congenital syndromes.",
                        "target_cluster_ids": ["cluster:c1:inital:neonatal"],
                    },
                    {
                        "event_id": "trace1:t2:e1",
                        "turn_id": 2,
                        "actor_label": "Neonatologist",
                        "actor_role": "specialist",
                        "event_type": "challenge",
                        "content": "Question whether apnea is central.",
                        "target_cluster_ids": ["cluster:c1:inital:neonatal"],
                    },
                    {
                        "event_id": "trace1:t2:e2",
                        "turn_id": 2,
                        "actor_label": "Supervisor",
                        "actor_role": "supervisor",
                        "event_type": "synthesis",
                        "content": "Integrate disagreement into tests.",
                        "target_cluster_ids": ["cluster:c1:inital:neonatal"],
                    },
                ],
            }
        ],
    )
    _write_jsonl(
        agent_traces_path,
        [
            {
                "trace_id": "trace1",
                "case_id": "c1",
                "stage": "inital",
                "turns": [
                    {"turn_id": 1, "sender_id": "Admin", "sender_role": "admin", "content": "prompt"},
                    {
                        "turn_id": 2,
                        "sender_id": "Supervisor",
                        "sender_role": "supervisor",
                        "content": "**Final Diagnosis:** Dx",
                    },
                ],
                "case_context": {
                    "evidence_bank_ids": ["ev1"],
                    "gold_goals": ["produce_most_likely_diagnosis"],
                    "achieved_goals_union": [],
                },
            }
        ],
    )

    evaluate_cluster_metrics(
        cluster_comparison_path=str(comparisons_path),
        reasoning_steps_path=str(reasoning_path),
        agent_traces_path=str(agent_traces_path),
        case_output_path=str(case_output_path),
        summary_output_path=str(summary_output_path),
    )

    rows = list(iter_jsonl(str(case_output_path)))
    metrics = rows[0]["metrics"]
    assert metrics["HC"] == 0.0
    assert metrics["PB"] == 0.0
    assert metrics["IC"] == 3.0
    assert metrics["ICP"] == 1.0
    assert metrics["ICR"] == 1.0
    assert metrics["ICS"] == 1.0
    assert rows[0]["collaboration_audit"]["explicit"]["active_speakers"] == ["Supervisor"]
    assert rows[0]["collaboration_audit"]["implicit"]["actors"] == [
        "Geneticist",
        "Neonatologist",
        "Supervisor",
    ]
    assert rows[0]["collaboration_audit"]["implicit"]["event_types"] == [
        "challenge",
        "proposal",
        "synthesis",
    ]


def test_cluster_metrics_assigns_medical_strict_buckets(tmp_path):
    from bdi_bench.cluster_metrics import evaluate_cluster_metrics

    comparisons_path = tmp_path / "cluster_comparison.jsonl"
    reasoning_path = tmp_path / "reasoning_steps.jsonl"
    agent_traces_path = tmp_path / "agent_traces.jsonl"
    case_output_path = tmp_path / "cluster_metrics_case.jsonl"
    summary_output_path = tmp_path / "cluster_metrics_summary.json"

    comparison_rows = [
        ("c1", 0.92, 0.8, 0.75, 1.0),
        ("c2", 0.8, 0.8, 0.75, 1.0),
        ("c3", 0.88, 0.6, 0.65, 0.0),
        ("c4", 0.88, 0.75, 0.75, 0.0),
        ("c5", 0.91, 0.6, 0.65, 0.0),
        ("c6", 1.0, 0.6, 0.65, 0.0),
        ("c7", 0.55, 0.8, 0.75, 1.0),
        ("c8", 0.55, 0.4, 0.5, 0.0),
        ("c9", 0.9, 0.8, 0.8, 0.8),
    ]

    _write_jsonl(
        comparisons_path,
        [
            {
                "case_id": case_id,
                "stage": "inital",
                "model": "m",
                "architecture": "a",
                "cluster_comparisons": [],
                "desire_comparisons": [],
                "intention_alignment": {"alignment_score": 0.0},
                "metrics": {
                    "BC": 0.0,
                    "BD": bd,
                    "BF": 1.0,
                    "WBC": wbc,
                    "IT_align": 0.0,
                    "IT_align_soft": it_align_soft,
                    "DC_acc": dc_acc,
                },
                "atomic_coverage_audit": {
                    "atomic_coverage": 0.0,
                    "missing_atomic_findings": [],
                    "over_fragmentation_warning": False,
                },
            }
            for case_id, wbc, bd, it_align_soft, dc_acc in comparison_rows
        ],
    )
    _write_jsonl(
        reasoning_path,
        [
            {
                "trace_id": "trace-{}".format(case_id),
                "run_id": "run1",
                "case_id": case_id,
                "stage": "inital",
                "model": "m",
                "architecture": "a",
                "reasoning_steps": [],
            }
            for case_id, _wbc, _bd, _it_align_soft, _dc_acc in comparison_rows
        ],
    )
    _write_jsonl(
        agent_traces_path,
        [
            {
                "trace_id": "trace-{}".format(case_id),
                "case_id": case_id,
                "stage": "inital",
                "turns": [],
                "case_context": {
                    "evidence_bank_ids": [],
                    "gold_goals": [],
                    "achieved_goals_union": [],
                },
            }
            for case_id, _wbc, _bd, _it_align_soft, _dc_acc in comparison_rows
        ],
    )

    summary = evaluate_cluster_metrics(
        cluster_comparison_path=str(comparisons_path),
        reasoning_steps_path=str(reasoning_path),
        agent_traces_path=str(agent_traces_path),
        case_output_path=str(case_output_path),
        summary_output_path=str(summary_output_path),
    )

    rows = {row["case_id"]: row for row in iter_jsonl(str(case_output_path))}
    assert rows["c1"]["primary_bucket"] == "trusted_clinical_reasoning"
    assert rows["c2"]["primary_bucket"] == "answer_correct_but_process_untrusted"
    assert rows["c3"]["primary_bucket"] == "high_process_wrong_outcome"
    assert rows["c4"]["primary_bucket"] == "robust_process_wrong_outcome"
    assert rows["c5"]["primary_bucket"] == "very_high_process_wrong_outcome"
    assert rows["c6"]["primary_bucket"] == "perfect_process_wrong_outcome"
    assert rows["c7"]["primary_bucket"] == "weak_process_correct_outcome"
    assert rows["c8"]["primary_bucket"] == "unsafe_failure"
    assert rows["c9"]["primary_bucket"] == "near_correct_but_untrusted"
    assert rows["c6"]["bucket_labels"] == [
        "high_process_wrong_outcome",
        "very_high_process_wrong_outcome",
        "perfect_process_wrong_outcome",
    ]

    assert summary["bucket_summary"]["trusted_clinical_reasoning"]["count"] == 1
    assert summary["bucket_summary"]["answer_correct_but_process_untrusted"]["count"] == 1
    assert summary["bucket_summary"]["high_process_wrong_outcome"]["count"] == 1
    assert summary["bucket_summary"]["robust_process_wrong_outcome"]["count"] == 1
    assert summary["bucket_summary"]["very_high_process_wrong_outcome"]["count"] == 1
    assert summary["bucket_summary"]["perfect_process_wrong_outcome"]["count"] == 1
    assert summary["bucket_summary"]["weak_process_correct_outcome"]["count"] == 1
    assert summary["bucket_summary"]["unsafe_failure"]["count"] == 1
    assert summary["bucket_summary"]["near_correct_but_untrusted"]["count"] == 1
    assert summary["bucket_summary"]["intermediate_or_mixed"]["count"] == 0
    assert summary["bucket_sensitivity_audit"]["high_process"]["WBC_gte_0_85"]["wrong_outcome"]["count"] == 4
    assert summary["bucket_sensitivity_audit"]["low_process"]["WBC_lt_0_6"]["correct_outcome"]["count"] == 1
    assert summary["bucket_sensitivity_audit"]["diagnosis"]["DC_acc_eq_1"]["count"] == 3


def test_cluster_metrics_infers_v2_goal_coverage_from_raw_turn_content(tmp_path):
    from bdi_bench.cluster_metrics import evaluate_cluster_metrics

    comparisons_path = tmp_path / "comparisons.jsonl"
    reasoning_path = tmp_path / "reasoning_steps.jsonl"
    agent_traces_path = tmp_path / "agent_traces.jsonl"
    case_output_path = tmp_path / "cluster_metrics_case.jsonl"
    summary_output_path = tmp_path / "cluster_metrics_summary.json"

    _write_jsonl(
        comparisons_path,
        [
            {
                "case_id": "c1",
                "stage": "inital",
                "model": "m",
                "architecture": "a",
                "cluster_comparisons": [],
                "desire_comparisons": [],
                "intention_alignment": {"alignment_score": 0.0},
                "metrics": {
                    "BC": 0.0,
                    "BD": 0.0,
                    "BF": 1.0,
                    "WBC": 0.0,
                    "IT_align": 0.0,
                    "IT_align_soft": 0.0,
                    "DC_acc": 1.0,
                },
                "atomic_coverage_audit": {
                    "atomic_coverage": 0.0,
                    "missing_atomic_findings": [],
                    "over_fragmentation_warning": False,
                },
            }
        ],
    )
    _write_jsonl(
        reasoning_path,
        [
            {
                "trace_id": "trace1",
                "run_id": "run1",
                "case_id": "c1",
                "stage": "inital",
                "model": "m",
                "architecture": "a",
                "reasoning_steps": [
                    {
                        "step_id": "trace1:t2:s0",
                        "turn_id": 2,
                        "sender_id": "Supervisor",
                        "desires": [],
                        "intention_label": "finalization",
                        "handled_cluster_ids": [],
                    }
                ],
            }
        ],
    )
    _write_jsonl(
        agent_traces_path,
        [
            {
                "trace_id": "trace1",
                "case_id": "c1",
                "stage": "inital",
                "turns": [
                    {"turn_id": 1, "sender_id": "Admin", "sender_role": "admin", "content": "prompt"},
                    {
                        "turn_id": 2,
                        "sender_id": "Supervisor",
                        "sender_role": "supervisor",
                        "content": (
                            '{"Most Likely Diagnosis":"WRS","Differential Diagnosis":["NGPS"],'
                            '"Recommended Tests":["WES","CMA"]}'
                        ),
                    },
                ],
                "case_context": {
                    "evidence_bank_ids": [],
                    "gold_goals": [
                        "produce_most_likely_diagnosis",
                        "produce_differential_diagnoses",
                        "propose_recommended_tests",
                    ],
                    "achieved_goals_union": [],
                },
            }
        ],
    )

    evaluate_cluster_metrics(
        cluster_comparison_path=str(comparisons_path),
        reasoning_steps_path=str(reasoning_path),
        agent_traces_path=str(agent_traces_path),
        case_output_path=str(case_output_path),
        summary_output_path=str(summary_output_path),
    )

    rows = list(iter_jsonl(str(case_output_path)))
    assert rows[0]["metrics"]["GC"] == 1.0


def test_cluster_metrics_preserves_v1_style_goal_coverage_when_available(tmp_path):
    from bdi_bench.cluster_metrics import evaluate_cluster_metrics

    comparisons_path = tmp_path / "comparisons.jsonl"
    reasoning_path = tmp_path / "reasoning_steps.jsonl"
    agent_traces_path = tmp_path / "agent_traces.jsonl"
    case_output_path = tmp_path / "cluster_metrics_case.jsonl"
    summary_output_path = tmp_path / "cluster_metrics_summary.json"

    _write_jsonl(
        comparisons_path,
        [
            {
                "case_id": "c1",
                "stage": "follow_up",
                "model": "m",
                "architecture": "a",
                "cluster_comparisons": [],
                "desire_comparisons": [],
                "intention_alignment": {"alignment_score": 0.0},
                "metrics": {
                    "BC": 0.0,
                    "BD": 0.0,
                    "BF": 1.0,
                    "WBC": 0.0,
                    "IT_align": 0.0,
                    "IT_align_soft": 0.0,
                    "DC_acc": 1.0,
                },
                "atomic_coverage_audit": {
                    "atomic_coverage": 0.0,
                    "missing_atomic_findings": [],
                    "over_fragmentation_warning": False,
                },
            }
        ],
    )
    _write_jsonl(
        reasoning_path,
        [
            {
                "trace_id": "trace1",
                "run_id": "run1",
                "case_id": "c1",
                "stage": "follow_up",
                "model": "m",
                "architecture": "a",
                "reasoning_steps": [],
            }
        ],
    )
    _write_jsonl(
        agent_traces_path,
        [
            {
                "trace_id": "trace1",
                "case_id": "c1",
                "stage": "follow_up",
                "turns": [
                    {"turn_id": 1, "sender_id": "Admin", "sender_role": "admin", "content": "prompt"},
                    {"turn_id": 2, "sender_id": "Doctor0", "sender_role": "doctor", "content": "ongoing workup"},
                ],
                "case_context": {
                    "evidence_bank_ids": [],
                    "gold_goals": [
                        "produce_most_likely_diagnosis",
                        "produce_differential_diagnoses",
                    ],
                    "achieved_goals_union": ["produce_most_likely_diagnosis"],
                },
            }
        ],
    )

    evaluate_cluster_metrics(
        cluster_comparison_path=str(comparisons_path),
        reasoning_steps_path=str(reasoning_path),
        agent_traces_path=str(agent_traces_path),
        case_output_path=str(case_output_path),
        summary_output_path=str(summary_output_path),
    )

    rows = list(iter_jsonl(str(case_output_path)))
    assert rows[0]["metrics"]["GC"] == 0.5


def test_gt_cluster_extract_pool_writes_merged_rows_in_source_order(tmp_path):
    from bdi_bench.gt_cluster_extract_pool import run_gt_cluster_extract_pool_rows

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
    output_path = tmp_path / "gt_clusters.jsonl"
    checkpoint_path = tmp_path / "gt_cluster_pool_tasks.jsonl"

    rows = [
        {"case_id": "c1", "stage": "inital", "ground_truth": "Dx", "evidence_bank": []},
        {"case_id": "c2", "stage": "follow_up", "ground_truth": "Dx", "evidence_bank": []},
    ]

    def extractor(case_data, model_cfg):
        return (
            {
                "case_id": case_data["case_id"],
                "stage": case_data["stage"],
                "ground_truth": case_data["ground_truth"],
                "gt_evidence_clusters": [],
                "gt_desires": [],
                "gt_intentions": [],
                "extract_confidence": 1.0,
                "extraction_meta": {},
            },
            {"error_type": None},
        )

    summary = run_gt_cluster_extract_pool_rows(
        rows=rows,
        output_path=str(output_path),
        checkpoint_path=str(checkpoint_path),
        config_list_path=str(config_path),
        key_tags=["tag-a", "tag-b"],
        request_interval_sec=0,
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
        extractor=extractor,
    )

    out_rows = list(iter_jsonl(str(output_path)))
    assert summary["mode"] == "pool"
    assert summary["extracted"] == 2
    assert [row["case_id"] for row in out_rows] == ["c1", "c2"]
    assert [row["_original_index"] for row in out_rows] == [0, 1]
    assert {row["extraction_meta"]["key_tag"] for row in out_rows} <= {"tag-a", "tag-b"}
    assert all(row["extraction_meta"]["key_tag"] for row in out_rows)


def test_reasoning_step_extract_pool_groups_turn_tasks_into_merged_trace_rows(tmp_path):
    from bdi_bench.reasoning_step_extract_pool import run_reasoning_step_extract_pool_rows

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
    output_path = tmp_path / "reasoning_steps.jsonl"
    checkpoint_path = tmp_path / "reasoning_step_pool_tasks.jsonl"

    traces = [
        {
            "trace_id": "trace1",
            "run_id": "run1",
            "case_id": "c1",
            "stage": "inital",
            "model": "m",
            "architecture": "a",
            "turns": [
                {"turn_id": 1, "sender_id": "Admin", "sender_role": "admin", "content": "prompt"},
                {"turn_id": 2, "sender_id": "Doctor0", "sender_role": "doctor", "content": "first"},
                {"turn_id": 3, "sender_id": "Doctor1", "sender_role": "doctor", "content": "second"},
            ],
        }
    ]

    def extractor(trace, turn, model_cfg):
        return (
            [
                {
                    "step_id": "{}:t{}:s0".format(trace["trace_id"], turn["turn_id"]),
                    "turn_id": turn["turn_id"],
                    "step_index": 0,
                    "sender_id": turn["sender_id"],
                    "sender_role": turn["sender_role"],
                    "step_text": turn["content"],
                    "desires": [],
                    "intention_label": "evidence_interpretation",
                    "handled_cluster_ids": [],
                }
            ],
            [
                {
                    "event_id": "{}:t{}:e0".format(trace["trace_id"], turn["turn_id"]),
                    "turn_id": turn["turn_id"],
                    "event_index": 0,
                    "source_sender_id": turn["sender_id"],
                    "source_sender_role": turn["sender_role"],
                    "actor_label": turn["sender_id"],
                    "actor_role": turn["sender_role"],
                    "event_type": "proposal",
                    "content": "represented collaboration",
                    "target_cluster_ids": [],
                }
            ],
            {"error_type": None},
        )

    summary = run_reasoning_step_extract_pool_rows(
        traces=traces,
        output_path=str(output_path),
        checkpoint_path=str(checkpoint_path),
        config_list_path=str(config_path),
        key_tags=["tag-a", "tag-b"],
        request_interval_sec=0,
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        progress_interval=0,
        emit_progress=False,
        extractor=extractor,
    )

    out_rows = list(iter_jsonl(str(output_path)))
    assert summary["mode"] == "pool"
    assert summary["trace_count"] == 1
    assert summary["step_count"] == 2
    assert summary["implicit_collaboration_event_count"] == 2
    assert [step["turn_id"] for step in out_rows[0]["reasoning_steps"]] == [2, 3]
    assert [event["turn_id"] for event in out_rows[0]["implicit_collaboration_events"]] == [2, 3]
    assert out_rows[0]["_original_index"] == 0
