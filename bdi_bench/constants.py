"""Frozen constants for BDI-Bench extraction format v1."""

from typing import Dict, List, Set, Tuple

INTENTION_LABELS: List[str] = [
    "frame_problem",
    "hypothesis_generation",
    "evidence_request_or_test_plan",
    "evidence_interpretation",
    "differential_refinement",
    "challenge_or_rebuttal",
    "consensus_building",
    "finalization",
]

OTHER_INTENTION_LABEL = "other"

DEFAULT_SECTIONS: List[str] = [
    "Basic Information",
    "Clinical Presentation",
    "Physical Examination",
    "Past Medical History",
    "Initial Test Results",
    "Further Diagnostic Tests",
]

INITAL_GOALS: List[str] = [
    "produce_most_likely_diagnosis",
    "produce_differential_diagnoses",
    "propose_recommended_tests",
]

FOLLOW_UP_GOALS: List[str] = [
    "produce_most_likely_diagnosis",
    "produce_differential_diagnoses",
]

DESIRE_TYPES: List[str] = [
    "diagnosis",
    "test",
    "consensus",
    "challenge",
    "other",
]

ALLOWED_TRANSITIONS: Set[Tuple[str, str]] = {
    # self-loops are valid
    *{(label, label) for label in INTENTION_LABELS},
    ("frame_problem", "hypothesis_generation"),
    ("frame_problem", "evidence_request_or_test_plan"),
    ("frame_problem", "challenge_or_rebuttal"),
    ("frame_problem", "consensus_building"),
    ("hypothesis_generation", "evidence_request_or_test_plan"),
    ("hypothesis_generation", "evidence_interpretation"),
    ("hypothesis_generation", "differential_refinement"),
    ("hypothesis_generation", "challenge_or_rebuttal"),
    ("hypothesis_generation", "consensus_building"),
    ("hypothesis_generation", "finalization"),
    ("evidence_request_or_test_plan", "evidence_interpretation"),
    ("evidence_request_or_test_plan", "differential_refinement"),
    ("evidence_request_or_test_plan", "hypothesis_generation"),
    ("evidence_request_or_test_plan", "consensus_building"),
    ("evidence_interpretation", "differential_refinement"),
    ("evidence_interpretation", "hypothesis_generation"),
    ("evidence_interpretation", "challenge_or_rebuttal"),
    ("evidence_interpretation", "consensus_building"),
    ("differential_refinement", "challenge_or_rebuttal"),
    ("differential_refinement", "consensus_building"),
    ("differential_refinement", "evidence_request_or_test_plan"),
    ("differential_refinement", "finalization"),
    ("challenge_or_rebuttal", "differential_refinement"),
    ("challenge_or_rebuttal", "consensus_building"),
    ("challenge_or_rebuttal", "evidence_request_or_test_plan"),
    ("challenge_or_rebuttal", "evidence_interpretation"),
    ("consensus_building", "differential_refinement"),
    ("consensus_building", "evidence_request_or_test_plan"),
    ("consensus_building", "finalization"),
    ("finalization", "finalization"),
}

QUALITY_THRESHOLDS: Dict[str, float] = {
    "schema_valid_rate_min": 0.98,
    "evidence_link_rate_min": 0.90,
    "unsupported_belief_computable_rate_min": 1.0,
}

GT_COMPARISON_DEFAULTS: Dict[str, float] = {
    "l2_similarity_threshold": 0.6,
    "l3_range_low": 0.3,
    "l3_range_high": 0.7,
    "l3_score_threshold": 4.0,
    "l3_max_calls_per_case": 50,
    "gt_max_beliefs": 30,
}
