import json
from pathlib import Path

import pytest

from bdi_bench.gt_quality_eval import evaluate_gt_quality, evaluate_gt_quality_pooled, summarize_quality_outputs
from bdi_bench.llm_client import LLMConfig


def _write_jsonl(path: Path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_evaluate_gt_quality_flags_hard_failures_and_zeroes_case_score(tmp_path: Path):
    cases_path = tmp_path / "bdi_cases.jsonl"
    gt_path = tmp_path / "gt_bdi.jsonl"
    hard_path = tmp_path / "hard_checks.jsonl"
    case_path = tmp_path / "quality_case.jsonl"
    summary_path = tmp_path / "quality_summary.json"

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "1001",
                "stage": "inital",
                "ground_truth": "Dx",
                "evidence_bank": [
                    {"evidence_id": "ev1", "sentence_text": "Persistent fever."},
                ],
                "gold_goals": ["produce_most_likely_diagnosis"],
            }
        ],
    )
    _write_jsonl(
        gt_path,
        [
            {
                "case_id": "1001",
                "stage": "inital",
                "gt_beliefs": [
                    {
                        "text": "Persistent fever",
                        "evidence_ids": ["missing"],
                        "certainty": 1.0,
                    }
                ],
                "gt_desires": [{"text": "Identify the most likely diagnosis"}],
                "gt_intentions": [{"intention_label": "not_allowed"}],
            }
        ],
    )

    summary = evaluate_gt_quality(
        bdi_cases_path=str(cases_path),
        gt_bdi_path=str(gt_path),
        hard_checks_output_path=str(hard_path),
        case_output_path=str(case_path),
        summary_output_path=str(summary_path),
        hard_fail_policy="zero_score",
    )

    assert summary["cases"] == 1
    assert summary["hard_failed_cases"] == 1
    rows = [json.loads(line) for line in case_path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["hard_fail"] is True
    assert rows[0]["proxy_score"] == 0.0
    assert "invalid_evidence_id" in rows[0]["hard_fail_reasons"]
    assert "invalid_intention_label" in rows[0]["hard_fail_reasons"]


def test_evaluate_gt_quality_scores_supported_atomic_beliefs(tmp_path: Path):
    cases_path = tmp_path / "bdi_cases.jsonl"
    gt_path = tmp_path / "gt_bdi.jsonl"

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "1002",
                "stage": "inital",
                "ground_truth": "Dx",
                "evidence_bank": [
                    {"evidence_id": "ev1", "sentence_text": "The patient has persistent fever."},
                    {"evidence_id": "ev2", "sentence_text": "CRP is elevated."},
                ],
                "gold_goals": [
                    "produce_most_likely_diagnosis",
                    "propose_recommended_tests",
                ],
            }
        ],
    )
    _write_jsonl(
        gt_path,
        [
            {
                "case_id": "1002",
                "stage": "inital",
                "gt_beliefs": [
                    {
                        "text": "Persistent fever",
                        "evidence_ids": ["ev1"],
                        "certainty": 1.0,
                    }
                ],
                "gt_desires": [
                    {
                        "text": "Identify the most likely diagnosis and recommend confirmatory tests"
                    }
                ],
                "gt_intentions": [
                    {"intention_label": "hypothesis_generation"},
                    {"intention_label": "evidence_request_or_test_plan"},
                    {"intention_label": "finalization"},
                ],
            }
        ],
    )

    summary = evaluate_gt_quality(
        bdi_cases_path=str(cases_path),
        gt_bdi_path=str(gt_path),
        hard_fail_policy="zero_score",
    )

    assert summary["hard_failed_cases"] == 0
    assert summary["mean_proxy_score"] == pytest.approx(1.0, abs=1e-6)


def test_evaluate_gt_quality_requires_required_fields_for_beliefs(tmp_path: Path):
    cases_path = tmp_path / "bdi_cases.jsonl"
    gt_path = tmp_path / "gt_bdi.jsonl"

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "1003",
                "stage": "inital",
                "ground_truth": "Dx",
                "evidence_bank": [{"evidence_id": "ev1", "sentence_text": "Fever."}],
                "gold_goals": [],
            }
        ],
    )
    _write_jsonl(
        gt_path,
        [
            {
                "case_id": "1003",
                "stage": "inital",
                "gt_beliefs": [{"text": ""}],
                "gt_desires": [],
                "gt_intentions": [],
            }
        ],
    )

    summary = evaluate_gt_quality(
        bdi_cases_path=str(cases_path),
        gt_bdi_path=str(gt_path),
        hard_fail_policy="zero_score",
    )

    assert summary["hard_failed_cases"] == 1


def test_evaluate_gt_quality_respects_configured_max_beliefs_limit(tmp_path: Path):
    cases_path = tmp_path / "bdi_cases.jsonl"
    gt_path = tmp_path / "gt_bdi.jsonl"

    evidence_bank = [
        {"evidence_id": f"ev{i}", "sentence_text": f"Finding {i} is present."}
        for i in range(1, 32)
    ]

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "1004",
                "stage": "inital",
                "ground_truth": "Dx",
                "evidence_bank": evidence_bank,
                "gold_goals": [],
            }
        ],
    )
    _write_jsonl(
        gt_path,
        [
            {
                "case_id": "1004",
                "stage": "inital",
                "gt_beliefs": [
                    {
                        "text": f"Finding {i} is present",
                        "evidence_ids": [f"ev{i}"],
                        "certainty": 1.0,
                    }
                    for i in range(1, 31)
                ],
                "gt_desires": [],
                "gt_intentions": [{"intention_label": "hypothesis_generation"}],
            },
            {
                "case_id": "1004",
                "stage": "inital",
                "gt_beliefs": [
                    {
                        "text": f"Finding {i} is present",
                        "evidence_ids": [f"ev{i}"],
                        "certainty": 1.0,
                    }
                    for i in range(1, 32)
                ],
                "gt_desires": [],
                "gt_intentions": [{"intention_label": "hypothesis_generation"}],
            },
        ],
    )

    summary = evaluate_gt_quality(
        bdi_cases_path=str(cases_path),
        gt_bdi_path=str(gt_path),
        hard_fail_policy="zero_score",
        max_beliefs=30,
    )

    assert summary["cases"] == 2
    assert summary["hard_failed_cases"] == 1


def test_evaluate_gt_quality_hybrid_uses_llm_verdicts_and_summary_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    cases_path = tmp_path / "bdi_cases.jsonl"
    gt_path = tmp_path / "gt_bdi.jsonl"
    case_path = tmp_path / "quality_case.jsonl"
    summary_path = tmp_path / "quality_summary.json"

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "2001",
                "stage": "inital",
                "ground_truth": "Dx",
                "evidence_bank": [
                    {"evidence_id": "ev1", "sentence_text": "Persistent fever is present."},
                ],
                "gold_goals": [],
            }
        ],
    )
    _write_jsonl(
        gt_path,
        [
            {
                "case_id": "2001",
                "stage": "inital",
                "gt_beliefs": [
                    {
                        "text": "Persistent fever and elevated CRP",
                        "evidence_ids": ["ev1"],
                        "certainty": 1.0,
                    }
                ],
                "gt_desires": [],
                "gt_intentions": [
                    {"intention_label": "hypothesis_generation"},
                    {"intention_label": "finalization"},
                ],
            }
        ],
    )

    monkeypatch.setattr(
        "bdi_bench.gt_quality_eval.load_llm_config_by_tag",
        lambda *args, **kwargs: LLMConfig(
            provider="compatible",
            model="judge-model",
            base_url="https://example.com",
            api_key="dummy",
        ),
    )

    def fake_generate_json(prompt, schema_name, model_cfg, system_prompt, max_retries_override=None):
        if schema_name == "gt_belief_semantic_judge":
            return (
                {
                    "supported_by_evidence": 1,
                    "atomic": 0,
                    "meta_belief": 1,
                    "requires_external_knowledge": 0,
                    "clinically_significant": 1,
                    "reason_short": "Belief is supported but bundles multiple points and includes process framing.",
                    "confidence": 0.82,
                },
                {"error_type": None, "retry_count": 0, "json_repair_applied": False},
            )
        if schema_name == "gt_intention_case_judge":
            return (
                {
                    "intention_reasonableness_score": 0.75,
                    "valid_transition_ratio": 1.0,
                    "issues": ["sequence is brief but acceptable"],
                    "reason_short": "Reasonable short diagnostic flow.",
                },
                {"error_type": None, "retry_count": 0, "json_repair_applied": False},
            )
        raise AssertionError(f"Unexpected schema_name: {schema_name}")

    monkeypatch.setattr("bdi_bench.gt_quality_eval.generate_json", fake_generate_json)

    summary = evaluate_gt_quality(
        bdi_cases_path=str(cases_path),
        gt_bdi_path=str(gt_path),
        case_output_path=str(case_path),
        summary_output_path=str(summary_path),
        hard_fail_policy="zero_score",
        judge_mode="hybrid",
        config_list_path=str(tmp_path / "config_list.json"),
        judge_model_tag="judge-tag",
        judge_request_interval_sec=0.0,
        judge_max_retries=1,
        judge_temperature=0.0,
    )

    rows = [json.loads(line) for line in case_path.read_text(encoding="utf-8").splitlines()]
    belief_eval = rows[0]["belief_evaluations"][0]

    assert belief_eval["supported_by_evidence"] == 1
    assert belief_eval["atomic"] == 0
    assert belief_eval["meta_belief"] == 1
    assert belief_eval["judge_method"] == "llm"
    assert belief_eval["judge_confidence"] == pytest.approx(0.82, abs=1e-6)
    assert belief_eval["judge_fallback"] is None
    assert rows[0]["belief_score"] == pytest.approx(0.65, abs=1e-6)
    assert rows[0]["intention_coherence_score"] == pytest.approx(0.75, abs=1e-6)
    assert rows[0]["intention_judge"]["method"] == "llm"
    assert rows[0]["proxy_score"] == pytest.approx(0.7175, abs=1e-6)
    assert summary["mean_support_rate"] == pytest.approx(1.0, abs=1e-6)
    assert summary["mean_atomic_rate"] == pytest.approx(0.0, abs=1e-6)
    assert summary["mean_meta_rate"] == pytest.approx(1.0, abs=1e-6)
    assert summary["mean_external_knowledge_rate"] == pytest.approx(0.0, abs=1e-6)
    assert summary["mean_clinically_significant_rate"] == pytest.approx(1.0, abs=1e-6)
    assert summary["mean_intention_reasonableness_score"] == pytest.approx(0.75, abs=1e-6)
    assert summary["judge_calls"] == 2
    assert summary["judge_fallback_count"] == 0
    assert summary["judge_model_tag"] == "judge-tag"


def test_evaluate_gt_quality_hybrid_falls_back_to_rules_on_judge_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    cases_path = tmp_path / "bdi_cases.jsonl"
    gt_path = tmp_path / "gt_bdi.jsonl"
    case_path = tmp_path / "quality_case.jsonl"

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "2002",
                "stage": "inital",
                "ground_truth": "Dx",
                "evidence_bank": [
                    {"evidence_id": "ev1", "sentence_text": "Persistent fever."},
                ],
                "gold_goals": [],
            }
        ],
    )
    _write_jsonl(
        gt_path,
        [
            {
                "case_id": "2002",
                "stage": "inital",
                "gt_beliefs": [
                    {
                        "text": "Persistent fever",
                        "evidence_ids": ["ev1"],
                        "certainty": 1.0,
                    }
                ],
                "gt_desires": [],
                "gt_intentions": [
                    {"intention_label": "hypothesis_generation"},
                    {"intention_label": "finalization"},
                ],
            }
        ],
    )

    monkeypatch.setattr(
        "bdi_bench.gt_quality_eval.load_llm_config_by_tag",
        lambda *args, **kwargs: LLMConfig(
            provider="compatible",
            model="judge-model",
            base_url="https://example.com",
            api_key="dummy",
        ),
    )
    monkeypatch.setattr(
        "bdi_bench.gt_quality_eval.generate_json",
        lambda *args, **kwargs: (
            None,
            {"error_type": "json_parse_failed", "retry_count": 1, "json_repair_applied": False},
        ),
    )

    summary = evaluate_gt_quality(
        bdi_cases_path=str(cases_path),
        gt_bdi_path=str(gt_path),
        case_output_path=str(case_path),
        hard_fail_policy="zero_score",
        judge_mode="hybrid",
        config_list_path=str(tmp_path / "config_list.json"),
        judge_model_tag="judge-tag",
        judge_request_interval_sec=0.0,
        judge_max_retries=1,
        judge_temperature=0.0,
    )

    rows = [json.loads(line) for line in case_path.read_text(encoding="utf-8").splitlines()]
    belief_eval = rows[0]["belief_evaluations"][0]

    assert belief_eval["judge_method"] == "rule"
    assert belief_eval["judge_fallback"] == "rule"
    assert rows[0]["intention_judge"]["method"] == "rule"
    assert rows[0]["belief_score"] == pytest.approx(1.0, abs=1e-6)
    assert rows[0]["intention_coherence_score"] == pytest.approx(1.0, abs=1e-6)
    assert rows[0]["proxy_score"] == pytest.approx(1.0, abs=1e-6)
    assert summary["judge_calls"] == 2
    assert summary["judge_fallback_count"] == 2
    assert summary["judge_error_counts"]["json_parse_failed"] == 2


def test_evaluate_gt_quality_hybrid_hard_fail_still_zeroes_proxy_score(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    cases_path = tmp_path / "bdi_cases.jsonl"
    gt_path = tmp_path / "gt_bdi.jsonl"
    case_path = tmp_path / "quality_case.jsonl"

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "2003",
                "stage": "inital",
                "ground_truth": "Dx",
                "evidence_bank": [{"evidence_id": "ev1", "sentence_text": "Persistent fever."}],
                "gold_goals": [],
            }
        ],
    )
    _write_jsonl(
        gt_path,
        [
            {
                "case_id": "2003",
                "stage": "inital",
                "gt_beliefs": [
                    {
                        "text": "Persistent fever",
                        "evidence_ids": ["missing"],
                        "certainty": 1.0,
                    }
                ],
                "gt_desires": [],
                "gt_intentions": [{"intention_label": "hypothesis_generation"}],
            }
        ],
    )

    monkeypatch.setattr(
        "bdi_bench.gt_quality_eval.load_llm_config_by_tag",
        lambda *args, **kwargs: LLMConfig(
            provider="compatible",
            model="judge-model",
            base_url="https://example.com",
            api_key="dummy",
        ),
    )

    summary = evaluate_gt_quality(
        bdi_cases_path=str(cases_path),
        gt_bdi_path=str(gt_path),
        case_output_path=str(case_path),
        hard_fail_policy="zero_score",
        judge_mode="hybrid",
        config_list_path=str(tmp_path / "config_list.json"),
        judge_model_tag="judge-tag",
        judge_request_interval_sec=0.0,
        judge_max_retries=1,
        judge_temperature=0.0,
    )

    rows = [json.loads(line) for line in case_path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["hard_fail"] is True
    assert rows[0]["proxy_score"] == 0.0
    assert summary["hard_failed_cases"] == 1


def test_evaluate_gt_quality_filters_rows_by_case_ids_batch(tmp_path: Path):
    cases_path = tmp_path / "bdi_cases.jsonl"
    gt_path = tmp_path / "gt_bdi.jsonl"
    case_ids_path = tmp_path / "case_ids.txt"
    case_path = tmp_path / "quality_case.jsonl"

    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "3001",
                "stage": "inital",
                "ground_truth": "Dx",
                "evidence_bank": [{"evidence_id": "ev1", "sentence_text": "Fever."}],
                "gold_goals": [],
            },
            {
                "case_id": "3002",
                "stage": "inital",
                "ground_truth": "Dx",
                "evidence_bank": [{"evidence_id": "ev1", "sentence_text": "Cough."}],
                "gold_goals": [],
            },
        ],
    )
    _write_jsonl(
        gt_path,
        [
            {
                "case_id": "3001",
                "stage": "inital",
                "gt_beliefs": [{"text": "Fever", "evidence_ids": ["ev1"]}],
                "gt_desires": [],
                "gt_intentions": [],
            },
            {
                "case_id": "3002",
                "stage": "inital",
                "gt_beliefs": [{"text": "Cough", "evidence_ids": ["ev1"]}],
                "gt_desires": [],
                "gt_intentions": [],
            },
        ],
    )
    case_ids_path.write_text("3001\n3002\n", encoding="utf-8")

    summary = evaluate_gt_quality(
        bdi_cases_path=str(cases_path),
        gt_bdi_path=str(gt_path),
        case_output_path=str(case_path),
        hard_fail_policy="zero_score",
        judge_mode="rule_only",
        case_ids_file=str(case_ids_path),
        batch_start=1,
        batch_size=1,
    )

    rows = [json.loads(line) for line in case_path.read_text(encoding="utf-8").splitlines()]
    assert summary["cases"] == 1
    assert rows[0]["case_id"] == "3002"


def test_summarize_quality_outputs_aggregates_merged_case_rows(tmp_path: Path):
    case_path = tmp_path / "quality_case.jsonl"
    summary_path = tmp_path / "quality_summary.json"
    _write_jsonl(
        case_path,
        [
            {
                "case_id": "4001",
                "stage": "inital",
                "belief_score": 0.5,
                "goal_alignment_score": 1.0,
                "intention_coherence_score": 0.8,
                "proxy_score": 0.62,
                "belief_evaluations": [
                    {
                        "supported_by_evidence": 1,
                        "atomic": 0,
                        "meta_belief": 0,
                        "requires_external_knowledge": 1,
                        "clinically_significant": 1,
                    }
                ],
                "hard_fail": False,
                "judge_calls": 2,
                "judge_fallback_count": 1,
                "judge_error_counts": {"json_parse_failed": 1},
            },
            {
                "case_id": "4002",
                "stage": "inital",
                "belief_score": 1.0,
                "goal_alignment_score": 1.0,
                "intention_coherence_score": 1.0,
                "proxy_score": 1.0,
                "belief_evaluations": [
                    {
                        "supported_by_evidence": 1,
                        "atomic": 1,
                        "meta_belief": 0,
                        "requires_external_knowledge": 0,
                        "clinically_significant": 1,
                    }
                ],
                "hard_fail": False,
                "judge_calls": 1,
                "judge_fallback_count": 0,
                "judge_error_counts": {},
            },
        ],
    )

    summary = summarize_quality_outputs(
        case_output_path=str(case_path),
        summary_output_path=str(summary_path),
        hard_fail_policy="zero_score",
        judge_model_tag="judge-a,judge-b",
    )

    assert summary["cases"] == 2
    assert summary["judge_calls"] == 3
    assert summary["judge_fallback_count"] == 1
    assert summary["judge_error_counts"]["json_parse_failed"] == 1
    assert summary["judge_model_tag"] == "judge-a,judge-b"


def test_evaluate_gt_quality_pooled_falls_back_after_task_failure_and_preserves_order(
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
    gt_path = tmp_path / "gt_bdi.jsonl"
    case_path = tmp_path / "quality_case.jsonl"
    hard_path = tmp_path / "hard_checks.jsonl"
    summary_path = tmp_path / "quality_summary.json"
    checkpoint_path = tmp_path / "judge_tasks.jsonl"
    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "5001",
                "stage": "inital",
                "ground_truth": "Dx",
                "evidence_bank": [{"evidence_id": "ev1", "sentence_text": "Persistent fever is present."}],
                "gold_goals": [],
            }
        ],
    )
    _write_jsonl(
        gt_path,
        [
            {
                "case_id": "5001",
                "stage": "inital",
                "_original_index": 7,
                "gt_beliefs": [{"text": "Persistent fever", "evidence_ids": ["ev1"], "certainty": 1.0}],
                "gt_desires": [],
                "gt_intentions": [{"intention_label": "hypothesis_generation"}],
            }
        ],
    )

    calls = []

    def fake_generate_json(prompt, schema_name, model_cfg, system_prompt, max_retries_override=None):
        calls.append(schema_name)
        if schema_name == "gt_belief_semantic_judge":
            return None, {"error_type": "url_error", "retry_count": 0, "json_repair_applied": False}
        return (
            {
                "intention_reasonableness_score": 0.5,
                "valid_transition_ratio": 1.0,
                "issues": [],
                "reason_short": "acceptable",
            },
            {"error_type": None, "retry_count": 0, "json_repair_applied": False},
        )

    monkeypatch.setattr("bdi_bench.gt_quality_eval.generate_json", fake_generate_json)

    summary = evaluate_gt_quality_pooled(
        bdi_cases_path=str(cases_path),
        gt_bdi_path=str(gt_path),
        hard_checks_output_path=str(hard_path),
        case_output_path=str(case_path),
        summary_output_path=str(summary_path),
        hard_fail_policy="zero_score",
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

    rows = [json.loads(line) for line in case_path.read_text(encoding="utf-8").splitlines()]
    assert calls.count("gt_belief_semantic_judge") == 1
    assert calls.count("gt_intention_case_judge") == 1
    assert rows[0]["_original_index"] == 7
    assert rows[0]["belief_evaluations"][0]["judge_fallback"] == "rule"
    assert rows[0]["belief_evaluations"][0]["judge_reason"] == "url_error"
    assert rows[0]["intention_judge"]["method"] == "llm"
    assert summary["mode"] == "pool"
    assert summary["worker_count"] == 2
    assert summary["pool_failed"] == 1
    assert summary["judge_fallback_count"] == 1
