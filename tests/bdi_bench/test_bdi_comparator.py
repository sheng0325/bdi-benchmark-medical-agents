import pytest

from bdi_bench.bdi_comparator import _extract_agent_bdi_from_trace, compare_gt_agent_bdi
from bdi_bench.llm_client import LLMConfig


def _dummy_cfg() -> LLMConfig:
    return LLMConfig(
        provider="compatible",
        model="demo-model",
        base_url="https://example.com",
        api_key="demo-key",
    )


def test_compare_uses_llm_for_belief_and_desire_semantics_even_when_text_matches(
    monkeypatch: pytest.MonkeyPatch,
):
    calls = []

    def fake_generate_json(**kwargs):
        calls.append(kwargs["schema_name"])
        if kwargs["schema_name"] == "belief_judge":
            return {"score": 5}, {"error_type": None}
        if kwargs["schema_name"] == "desire_judge":
            return {"score": 5}, {"error_type": None}
        raise AssertionError("unexpected schema")

    monkeypatch.setattr("bdi_bench.bdi_comparator.generate_json", fake_generate_json)

    gt_bdi = {
        "case_id": "c1",
        "stage": "inital",
        "ground_truth": "Dx",
        "gt_beliefs": [{"text": "Persistent fever", "evidence_ids": ["ev1"]}],
        "gt_desires": [{"text": "Order blood cultures", "desire_type": "test"}],
        "gt_intentions": [
            {"intention_label": "frame_problem"},
            {"intention_label": "hypothesis_generation"},
        ],
    }
    agent_bdi = {
        "beliefs": [{"text": "Persistent fever", "evidence_ids": ["ev1"]}],
        "desires": [{"text": "Order blood cultures"}],
        "intentions": [
            {"intention_label": "frame_problem"},
            {"intention_label": "hypothesis_generation"},
        ],
    }

    result = compare_gt_agent_bdi(
        gt_bdi=gt_bdi,
        agent_bdi=agent_bdi,
        model_cfg=_dummy_cfg(),
    )

    assert calls == ["belief_judge", "desire_judge"]
    assert result["belief_comparisons"][0]["match_layer"] == 3
    assert result["desire_comparisons"][0]["match_layer"] == 3
    assert result["metrics"]["BC"] == pytest.approx(1.0)
    assert result["metrics"]["BD"] == pytest.approx(1.0)
    assert result["metrics"]["BF"] == pytest.approx(0.0)
    assert result["metrics"]["IT_align"] == pytest.approx(1.0)
    assert result["l3_calls_total"] == 2


def test_compare_intention_alignment_remains_rule_based(
    monkeypatch: pytest.MonkeyPatch,
):
    calls = []

    def fake_generate_json(**kwargs):
        calls.append(kwargs["schema_name"])
        return {"score": 5}, {"error_type": None}

    monkeypatch.setattr("bdi_bench.bdi_comparator.generate_json", fake_generate_json)

    gt_bdi = {
        "case_id": "c2",
        "stage": "inital",
        "ground_truth": "Dx",
        "gt_beliefs": [{"text": "Persistent fever", "evidence_ids": ["ev1"]}],
        "gt_desires": [{"text": "Order blood cultures", "desire_type": "test"}],
        "gt_intentions": [
            {"intention_label": "frame_problem"},
            {"intention_label": "hypothesis_generation"},
            {"intention_label": "differential_refinement"},
        ],
    }
    agent_bdi = {
        "beliefs": [{"text": "Persistent fever", "evidence_ids": ["ev1"]}],
        "desires": [{"text": "Order blood cultures"}],
        "intentions": [
            {"intention_label": "frame_problem"},
            {"intention_label": "consensus_building"},
        ],
    }

    result = compare_gt_agent_bdi(
        gt_bdi=gt_bdi,
        agent_bdi=agent_bdi,
        model_cfg=_dummy_cfg(),
    )

    assert calls == ["belief_judge", "desire_judge"]
    assert result["intention_alignment"]["gt_intentions"] == [
        "frame_problem",
        "hypothesis_generation",
        "differential_refinement",
    ]
    assert result["intention_alignment"]["agent_intentions"] == [
        "frame_problem",
        "consensus_building",
    ]
    assert result["metrics"]["IT_align"] == pytest.approx(1 / 3)


def test_extract_agent_bdi_ignores_initial_prompt_turn():
    trace = {
        "turns": [
                {
                    "turn_id": 1,
                    "sender_id": "Admin",
                    "sender_role": "admin",
                    "bdi_state": {
                        "beliefs_supported": [
                            {"belief_id": "prompt_b1", "text": "Case prompt finding"}
                        ],
                        "desires": [
                            {"desire_id": "prompt_d1", "text": "Ask agents to diagnose"}
                        ],
                        "intention_label": "frame_problem",
                },
            },
            {
                "turn_id": 2,
                "sender_id": "Doctor0",
                "sender_role": "doctor",
                "bdi_state": {
                    "beliefs_supported": [
                        {"belief_id": "agent_b1", "text": "Agent-supported finding"}
                    ],
                    "desires": [
                        {"desire_id": "agent_d1", "text": "Refine diagnosis"}
                    ],
                    "intention_label": "hypothesis_generation",
                },
            },
        ]
    }

    extracted = _extract_agent_bdi_from_trace(trace)

    assert [belief["belief_id"] for belief in extracted["beliefs"]] == ["agent_b1"]
    assert [desire["desire_id"] for desire in extracted["desires"]] == ["agent_d1"]
    assert extracted["intentions"] == [{"intention_label": "hypothesis_generation"}]
