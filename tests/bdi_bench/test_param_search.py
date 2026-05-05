import pytest

from bdi_bench.param_search import (
    DEFAULT_PARAM_CONFIGS,
    _build_agent_trace_cmd,
    select_pilot_case_ids,
    summarize_audit_rows,
    summarize_search_result,
)


def test_default_param_configs_include_planned_search_tracks():
    names = [cfg["name"] for cfg in DEFAULT_PARAM_CONFIGS]

    assert names == ["baseline", "a_track", "coverage_balanced", "high_recall_audit"]
    assert DEFAULT_PARAM_CONFIGS[1]["max_beliefs_per_turn"] == 7
    assert DEFAULT_PARAM_CONFIGS[2]["belief_min_overlap"] == 0.30
    assert DEFAULT_PARAM_CONFIGS[3]["support_labels"] == "supported,partial"


def test_build_agent_trace_cmd_forwards_model_tag_resolution_args():
    class Args:
        extract_mode = "llm"
        verify_mode = "lexical"
        model_config = "/repo/configs/bdi/model_provider.yaml"
        config_list_path = "/repo/configs/config_list.json"
        model_tag = "siliconflow-deepseek-v3.2-001"

    cmd = _build_agent_trace_cmd(
        repo_root="/repo",
        input_dir="/repo/input",
        agent_dir="/repo/output/agent_traces",
        case_ids_file="/repo/output/selected_case_ids.txt",
        config=DEFAULT_PARAM_CONFIGS[0],
        args=Args(),
    )

    assert "--config_list" in cmd
    assert "/repo/configs/config_list.json" in cmd
    assert "--model_tag" in cmd
    assert "siliconflow-deepseek-v3.2-001" in cmd


def test_select_pilot_case_ids_stratifies_by_bc():
    rows = [
        {"case_id": "case_{:02d}".format(i), "metrics": {"BC": i / 89}}
        for i in range(90)
    ]

    selected = select_pilot_case_ids(rows, per_bucket=10)

    assert len(selected) == 30
    assert selected[:10] == ["case_{:02d}".format(i) for i in range(10)]
    assert selected[10:20] == ["case_{:02d}".format(i) for i in range(40, 50)]
    assert selected[20:] == ["case_{:02d}".format(i) for i in range(80, 90)]


def test_summarize_audit_rows_computes_judge_rates():
    summary = summarize_audit_rows(
        [
            {"judge_verdict": "correct_match"},
            {"judge_verdict": "correct_match"},
            {"judge_verdict": "partial_match"},
            {"judge_verdict": "wrong_match"},
        ]
    )

    assert summary["audited_matches"] == 4
    assert summary["judge_correct_rate"] == pytest.approx(0.5)
    assert summary["judge_partial_rate"] == pytest.approx(0.25)
    assert summary["judge_noise_rate"] == pytest.approx(0.25)


def test_summarize_search_result_combines_metric_extraction_and_audit_stats():
    result = summarize_search_result(
        config_name="coverage_balanced",
        case_metric_rows=[
            {
                "metrics": {"BC": 0.5, "BD": 0.75, "BF": 0.5, "DC_acc": 1.0},
                "gt_comparison": {"gt_belief_count": 20, "agent_belief_count": 12},
            },
            {
                "metrics": {"BC": 0.7, "BD": 0.5, "BF": 0.3, "DC_acc": 0.0},
                "gt_comparison": {"gt_belief_count": 10, "agent_belief_count": 15},
            },
        ],
        extraction_rows=[
            {
                "belief_count_raw": 10,
                "belief_count_kept": 7,
                "belief_drop_reason_counts": {"low_overlap": 3},
            },
            {
                "belief_count_raw": 8,
                "belief_count_kept": 8,
                "belief_drop_reason_counts": {},
            },
        ],
        audit_rows=[
            {"judge_verdict": "correct_match"},
            {"judge_verdict": "wrong_match"},
        ],
    )

    assert result["config_name"] == "coverage_balanced"
    assert result["BC"] == pytest.approx(0.6)
    assert result["agent_belief_mean"] == pytest.approx(13.5)
    assert result["agent_gt_belief_ratio_mean"] == pytest.approx((12 / 20 + 15 / 10) / 2)
    assert result["raw_belief_mean"] == pytest.approx(9)
    assert result["kept_belief_mean"] == pytest.approx(7.5)
    assert result["belief_drop_rate"] == pytest.approx(3 / 18, abs=1e-6)
    assert result["low_overlap_drops"] == 3
    assert result["judge_noise_rate"] == pytest.approx(0.5)
