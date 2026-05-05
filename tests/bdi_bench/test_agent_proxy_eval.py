import json
from pathlib import Path

import pytest

from bdi_bench.agent_proxy_eval import evaluate_agent_proxy
from bdi_bench.agent_semantic_eval import _semantic_progress_total, evaluate_agent_semantics, evaluate_agent_semantics_pooled
from bdi_bench.llm_client import LLMConfig


def _write_json(path: Path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _verified_row(**overrides):
    row = {
        "run_id": "run-1",
        "case_id": "3001",
        "stage": "inital",
        "turn_id": 1,
        "speaker_id": "DoctorA",
        "speaker_role": "specialist",
        "content": "Fever persists and CRP is elevated.",
        "model": "demo-model",
        "architecture": "debate",
        "beliefs": [
            {
                "belief_id": "b1",
                "text": "Persistent fever",
                "belief_support": "supported",
                "verified_evidence_ids": ["ev1"],
                "candidate_evidence_ids": ["ev1"],
                "verification_score": 0.92,
            },
            {
                "belief_id": "b2",
                "text": "Elevated CRP",
                "belief_support": "partial",
                "verified_evidence_ids": ["ev2"],
                "candidate_evidence_ids": ["ev2"],
                "verification_score": 0.65,
            },
        ],
        "desires": [{"text": "Determine the diagnosis", "desire_type": "diagnosis"}],
        "intentions": [{"intention_label": "hypothesis_generation"}],
        "extract_confidence": 0.95,
        "parser_status": "success",
        "belief_support": "supported",
        "verified_evidence_ids": ["ev1", "ev2"],
        "verification_score": 0.9,
        "retry_count": 1,
        "json_repair_applied": False,
        "error_type": "",
        "belief_count_raw": 3,
        "belief_count_kept": 2,
        "belief_drop_reason_counts": {"low_overlap": 1},
    }
    row.update(overrides)
    return row


def test_evaluate_agent_semantics_hybrid_uses_llm_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    cases_path = tmp_path / "bdi_cases.jsonl"
    verified_path = tmp_path / "verified.jsonl"
    traces_path = tmp_path / "traces.jsonl"
    case_output_path = tmp_path / "semantic_case.jsonl"
    summary_output_path = tmp_path / "semantic_summary.json"

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "3001",
                "stage": "inital",
                "ground_truth": "Dx",
                "evidence_bank": [
                    {"evidence_id": "ev1", "sentence_text": "Persistent fever is documented."},
                    {"evidence_id": "ev2", "sentence_text": "CRP is elevated."},
                ],
                "gold_goals": ["produce_most_likely_diagnosis"],
            }
        ],
    )
    _write_jsonl(verified_path, [_verified_row(turn_id=2)])
    _write_jsonl(
        traces_path,
        [
            {
                "run_id": "run-1",
                "case_id": "3001",
                "stage": "inital",
                "model": "demo-model",
                "architecture": "debate",
                "case_context": {"gold_goals": ["produce_most_likely_diagnosis"]},
                "turns": [
                    {
                        "turn_id": 2,
                        "sender_id": "DoctorA",
                        "bdi_state": {
                            "beliefs_supported": [
                                {
                                    "belief_id": "b1",
                                    "text": "Persistent fever",
                                    "evidence_ids": ["ev1"],
                                }
                            ],
                            "intention_label": "hypothesis_generation",
                        },
                    },
                    {
                        "turn_id": 3,
                        "sender_id": "DoctorB",
                        "bdi_state": {
                            "beliefs_supported": [],
                            "intention_label": "finalization",
                        },
                    },
                ],
            }
        ],
    )

    responses = [
        (
            {
                "supported_by_evidence": 1,
                "atomic": 1,
                "meta_belief": 0,
                "requires_external_knowledge": 0,
                "clinically_significant": 1,
                "reason_short": "Supported by the cited sentence.",
                "confidence": 0.91,
            },
            {"error_type": None},
        ),
        (None, {"error_type": "timeout"}),
    ]

    monkeypatch.setattr(
        "bdi_bench.agent_semantic_eval.load_llm_config_by_tag",
        lambda **_: LLMConfig(provider="compatible", model="demo", base_url="https://example.com", api_key="k"),
    )
    monkeypatch.setattr(
        "bdi_bench.agent_semantic_eval.generate_json",
        lambda **_: responses.pop(0),
    )

    summary = evaluate_agent_semantics(
        bdi_cases_path=str(cases_path),
        verified_path=str(verified_path),
        agent_traces_path=str(traces_path),
        case_output_path=str(case_output_path),
        summary_output_path=str(summary_output_path),
        judge_mode="hybrid",
        config_list_path=str(tmp_path / "config_list.json"),
        judge_model_tag="demo-tag",
    )

    rows = [json.loads(line) for line in case_output_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["belief_evaluations"][0]["judge_method"] == "llm"
    assert rows[0]["belief_evaluations"][0]["judge_confidence"] == pytest.approx(0.91)
    assert rows[0]["intention_judge"]["method"] == "rule"
    assert rows[0]["intention_judge"]["reason"] == "timeout"
    assert rows[0]["judge_fallback_count"] == 1
    assert summary["judge_calls"] == 2
    assert summary["judge_fallback_count"] == 1
    assert summary["mean_support_rate"] == pytest.approx(1.0)


def test_semantic_progress_total_counts_beliefs_and_case_level_judges():
    traces = [
        {
            "turns": [
                {"bdi_state": {"beliefs_supported": [{"belief_id": "b1"}, {"belief_id": "b2"}]}},
                {"bdi_state": {"beliefs_supported": []}},
            ]
        },
        {
            "turns": [
                {"bdi_state": {"beliefs_supported": [{"belief_id": "b3"}]}},
            ]
        },
    ]

    # 3 belief-level judge items + 2 case-level intention judge items
    assert _semantic_progress_total(traces) == 5


def test_semantic_progress_total_ignores_initial_prompt_beliefs():
    traces = [
        {
            "turns": [
                {
                    "turn_id": 1,
                    "sender_id": "Admin",
                    "sender_role": "admin",
                    "bdi_state": {
                        "beliefs_supported": [
                            {"belief_id": "prompt_b1"},
                            {"belief_id": "prompt_b2"},
                        ]
                    },
                },
                {
                    "turn_id": 2,
                    "sender_id": "Doctor0",
                    "sender_role": "doctor",
                    "bdi_state": {"beliefs_supported": [{"belief_id": "agent_b1"}]},
                },
            ]
        }
    ]

    # 1 agent belief-level judge item + 1 case-level intention judge item
    assert _semantic_progress_total(traces) == 2


def test_evaluate_agent_proxy_aggregates_verified_and_semantic_metrics(tmp_path: Path):
    verified_path = tmp_path / "verified.jsonl"
    semantic_case_path = tmp_path / "semantic_case.jsonl"
    case_output_path = tmp_path / "agent_proxy_case.jsonl"
    summary_output_path = tmp_path / "agent_proxy_summary.json"

    _write_jsonl(
        verified_path,
        [
            _verified_row(turn_id=2),
            _verified_row(
                turn_id=3,
                parser_status="success",
                beliefs=[
                    {
                        "belief_id": "b3",
                        "text": "Mild anemia",
                        "belief_support": "unsupported",
                        "verified_evidence_ids": [],
                        "candidate_evidence_ids": ["ev3"],
                        "verification_score": 0.2,
                    }
                ],
                intentions=[{"intention_label": "finalization"}],
                belief_count_raw=2,
                belief_count_kept=1,
                belief_drop_reason_counts={"meta_belief": 1},
                retry_count=0,
                json_repair_applied=True,
            ),
        ],
    )
    _write_jsonl(
        semantic_case_path,
        [
            {
                "case_id": "3001",
                "stage": "inital",
                "belief_evaluations": [
                    {
                        "supported_by_evidence": 1,
                        "atomic": 1,
                        "meta_belief": 0,
                        "requires_external_knowledge": 0,
                        "clinically_significant": 1,
                    },
                    {
                        "supported_by_evidence": 0,
                        "atomic": 1,
                        "meta_belief": 1,
                        "requires_external_knowledge": 1,
                        "clinically_significant": 0,
                    },
                ],
                "intention_reasonableness_score": 0.75,
                "intention_judge": {"valid_transition_ratio": 1.0},
            }
        ],
    )

    summary = evaluate_agent_proxy(
        verified_path=str(verified_path),
        semantic_case_path=str(semantic_case_path),
        case_output_path=str(case_output_path),
        summary_output_path=str(summary_output_path),
    )

    assert summary["cases"] == 1
    assert summary["schema_valid_rate"] == pytest.approx(1.0)
    assert summary["parser_success_rate"] == pytest.approx(1.0)
    assert summary["evidence_link_rate"] == pytest.approx(2 / 3, abs=1e-6)
    assert summary["unsupported_belief_rate"] == pytest.approx(1 / 3, abs=1e-6)
    assert summary["raw_belief_mean"] == pytest.approx(5 / 2, abs=1e-6)
    assert summary["kept_belief_mean"] == pytest.approx(3 / 2, abs=1e-6)
    assert summary["belief_drop_rate"] == pytest.approx(2 / 5, abs=1e-6)
    assert summary["meta_belief_drop_rate"] == pytest.approx(1 / 5, abs=1e-6)
    assert summary["low_overlap_drop_rate"] == pytest.approx(1 / 5, abs=1e-6)
    assert summary["mean_meta_rate"] == pytest.approx(0.5)
    assert summary["mean_intention_reasonableness_score"] == pytest.approx(0.75)


def test_evaluate_agent_proxy_ignores_initial_prompt_verified_rows(tmp_path: Path):
    verified_path = tmp_path / "verified.jsonl"
    semantic_case_path = tmp_path / "semantic_case.jsonl"
    case_output_path = tmp_path / "agent_proxy_case.jsonl"
    summary_output_path = tmp_path / "agent_proxy_summary.json"

    _write_jsonl(
        verified_path,
        [
            _verified_row(
                turn_id=1,
                speaker_id="Admin",
                speaker_role="admin",
                beliefs=[
                    {
                        "belief_id": "prompt_b1",
                        "text": "Case prompt finding",
                        "belief_support": "supported",
                        "verified_evidence_ids": ["ev1"],
                        "candidate_evidence_ids": ["ev1"],
                        "verification_score": 1.0,
                    },
                    {
                        "belief_id": "prompt_b2",
                        "text": "Another prompt finding",
                        "belief_support": "supported",
                        "verified_evidence_ids": ["ev2"],
                        "candidate_evidence_ids": ["ev2"],
                        "verification_score": 1.0,
                    },
                ],
                belief_count_raw=2,
                belief_count_kept=2,
            ),
            _verified_row(
                turn_id=2,
                speaker_id="Doctor0",
                speaker_role="doctor",
                beliefs=[
                    {
                        "belief_id": "agent_b1",
                        "text": "Agent finding",
                        "belief_support": "unsupported",
                        "verified_evidence_ids": [],
                        "candidate_evidence_ids": ["ev3"],
                        "verification_score": 0.2,
                    }
                ],
                belief_count_raw=1,
                belief_count_kept=1,
                belief_drop_reason_counts={},
            ),
        ],
    )
    _write_jsonl(
        semantic_case_path,
        [
            {
                "case_id": "3001",
                "stage": "inital",
                "belief_evaluations": [],
                "intention_reasonableness_score": 0.0,
            }
        ],
    )

    summary = evaluate_agent_proxy(
        verified_path=str(verified_path),
        semantic_case_path=str(semantic_case_path),
        case_output_path=str(case_output_path),
        summary_output_path=str(summary_output_path),
    )

    assert summary["raw_belief_mean"] == pytest.approx(1.0)
    assert summary["kept_belief_mean"] == pytest.approx(1.0)
    assert summary["evidence_link_rate"] == pytest.approx(0.0)
    assert summary["unsupported_belief_rate"] == pytest.approx(1.0)


def test_evaluate_agent_semantics_pooled_rebuilds_case_rows_and_preserves_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    config_path = tmp_path / "config_list.json"
    config_path.write_text(
        json.dumps(
            [
                {"model": "judge", "base_url": "https://example.com", "api_key": "k1", "tags": ["tag-a"]},
                {"model": "judge", "base_url": "https://example.com", "api_key": "k2", "tags": ["tag-b"]},
            ]
        ),
        encoding="utf-8",
    )
    cases_path = tmp_path / "bdi_cases.jsonl"
    verified_path = tmp_path / "verified.jsonl"
    traces_path = tmp_path / "traces.jsonl"
    case_output_path = tmp_path / "semantic_case.jsonl"
    checkpoint_path = tmp_path / "semantic_judge_tasks.jsonl"
    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "6001",
                "stage": "inital",
                "ground_truth": "Dx",
                "evidence_bank": [
                    {"evidence_id": "ev1", "sentence_text": "Persistent fever is documented."},
                    {"evidence_id": "ev2", "sentence_text": "CRP is elevated."},
                ],
                "gold_goals": [],
            }
        ],
    )
    _write_jsonl(verified_path, [_verified_row(case_id="6001", turn_id=2)])
    _write_jsonl(
        traces_path,
        [
            {
                "run_id": "run-1",
                "case_id": "6001",
                "stage": "inital",
                "_original_index": 4,
                "model": "demo-model",
                "architecture": "debate",
                "turns": [
                    {
                        "turn_id": 2,
                        "sender_id": "DoctorA",
                        "bdi_state": {
                            "beliefs_supported": [
                                {"belief_id": "b1", "text": "Persistent fever", "evidence_ids": ["ev1"]}
                            ],
                            "intention_label": "hypothesis_generation",
                        },
                    }
                ],
            }
        ],
    )

    def fake_generate_json(prompt, schema_name, model_cfg, system_prompt, max_retries_override=None):
        if schema_name == "agent_belief_semantic_judge":
            return (
                {
                    "supported_by_evidence": 1,
                    "atomic": 1,
                    "meta_belief": 0,
                    "requires_external_knowledge": 0,
                    "clinically_significant": 1,
                    "reason_short": "supported",
                    "confidence": 0.9,
                },
                {"error_type": None, "retry_count": 0, "json_repair_applied": False},
            )
        return None, {"error_type": "timeout", "retry_count": 0, "json_repair_applied": False}

    monkeypatch.setattr("bdi_bench.agent_semantic_eval.generate_json", fake_generate_json)

    summary = evaluate_agent_semantics_pooled(
        bdi_cases_path=str(cases_path),
        verified_path=str(verified_path),
        agent_traces_path=str(traces_path),
        case_output_path=str(case_output_path),
        config_list_path=str(config_path),
        key_tags=["tag-a", "tag-b"],
        checkpoint_path=str(checkpoint_path),
        task_max_attempts=1,
        retry_cooldown_initial=0,
        retry_cooldown_max=0,
        request_interval_sec=0,
        progress_interval=0,
        emit_progress=False,
    )

    rows = [json.loads(line) for line in case_output_path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["_original_index"] == 4
    assert rows[0]["belief_evaluations"][0]["judge_method"] == "llm"
    assert rows[0]["intention_judge"]["method"] == "rule"
    assert rows[0]["intention_judge"]["reason"] == "timeout"
    assert summary["mode"] == "pool"
    assert summary["worker_count"] == 2
    assert summary["pool_failed"] == 1
    assert summary["judge_fallback_count"] == 1
