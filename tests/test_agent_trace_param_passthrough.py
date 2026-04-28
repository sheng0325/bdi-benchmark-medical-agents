from argparse import Namespace
from pathlib import Path

from agent_trace.bdi_agent_trace_from_output_dir import (
    _build_extract_cmd,
    _build_verify_cmd,
)


def test_build_extract_cmd_forwards_belief_tuning_parameters():
    args = Namespace(
        extract_mode="llm",
        quality_profile="eval_balanced",
        chunk_chars=2800,
        max_retries=4,
        belief_min_overlap=0.38,
        max_beliefs_per_turn=7,
        evidence_context_top_k=12,
        filter_meta_beliefs=True,
    )

    cmd = _build_extract_cmd(
        repo_root=Path("/repo"),
        raw_jsonl=Path("/out/raw.jsonl"),
        cases_jsonl=Path("/out/cases.jsonl"),
        extracted_jsonl=Path("/out/extracted.jsonl"),
        args=args,
        resolved_model_config="/out/model.json",
    )

    assert "--quality_profile" in cmd
    assert "eval_balanced" in cmd
    assert "--belief_min_overlap" in cmd
    assert "0.38" in cmd
    assert "--max_beliefs_per_turn" in cmd
    assert "7" in cmd
    assert "--evidence_context_top_k" in cmd
    assert "12" in cmd
    assert "--filter_meta_beliefs" in cmd


def test_build_verify_cmd_forwards_judge_and_linkage_parameters():
    args = Namespace(
        verify_mode="llm",
        verify_quality_profile="eval_balanced",
        support_tau=0.7,
        partial_tau=0.4,
        candidate_top_k=10,
        verify_max_retries=5,
        link_policy="strict",
    )

    cmd = _build_verify_cmd(
        repo_root=Path("/repo"),
        extracted_jsonl=Path("/out/extracted.jsonl"),
        cases_jsonl=Path("/out/cases.jsonl"),
        verified_jsonl=Path("/out/verified.jsonl"),
        args=args,
        resolved_model_config="/out/model.json",
    )

    assert "--quality_profile" in cmd
    assert "eval_balanced" in cmd
    assert "--support_tau" in cmd
    assert "0.7" in cmd
    assert "--partial_tau" in cmd
    assert "0.4" in cmd
    assert "--candidate_top_k" in cmd
    assert "10" in cmd
    assert "--link_policy" in cmd
    assert "strict" in cmd
