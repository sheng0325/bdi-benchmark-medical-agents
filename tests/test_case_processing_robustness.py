import pytest

from utils.utils import prase_json, simple_retry


def test_simple_retry_does_not_retry_non_retryable_exceptions():
    attempts = {"count": 0}

    @simple_retry(max_attempts=5, delay=0, non_retry_exceptions=(ValueError,))
    def flaky():
        attempts["count"] += 1
        raise ValueError("bad payload")

    with pytest.raises(ValueError, match="bad payload"):
        flaky()

    assert attempts["count"] == 1


def test_prase_json_parses_plain_json_object():
    payload = prase_json('{"top_k_specialists": ["Neurology", "Cardiology"]}')

    assert payload["top_k_specialists"] == ["Neurology", "Cardiology"]


def test_usage_summary_missing_total_cost_defaults_to_zero():
    from utils.utils import safe_total_cost_from_summary

    assert safe_total_cost_from_summary(None) == 0.0
    assert safe_total_cost_from_summary({}) == 0.0
    assert safe_total_cost_from_summary({"total_cost": None}) == 0.0


def test_usage_summary_reads_total_cost_when_present():
    from utils.utils import safe_total_cost_from_summary

    assert safe_total_cost_from_summary({"total_cost": 1.25}) == 1.25


def test_result_cost_missing_total_cost_defaults_to_zero():
    from utils.utils import safe_total_cost_from_result_cost

    assert safe_total_cost_from_result_cost(None) == 0.0
    assert safe_total_cost_from_result_cost({}) == 0.0
    assert safe_total_cost_from_result_cost({"usage_including_cached_inference": None}) == 0.0


def test_result_cost_reads_nested_total_cost_when_present():
    from utils.utils import safe_total_cost_from_result_cost

    assert (
        safe_total_cost_from_result_cost(
            {"usage_including_cached_inference": {"total_cost": 2.5}}
        )
        == 2.5
    )


def test_require_specialist_payload_rejects_missing_top_k_specialists():
    from utils.utils import NonRetryableCaseError, require_specialist_payload

    with pytest.raises(NonRetryableCaseError, match="top_k_specialists"):
        require_specialist_payload({}, expected_count=3, context="case 1")


def test_require_specialist_payload_rejects_wrong_count():
    from utils.utils import NonRetryableCaseError, require_specialist_payload

    with pytest.raises(NonRetryableCaseError, match="Expected 3 specialists"):
        require_specialist_payload(
            {"top_k_specialists": ["Neurology", "Cardiology"]},
            expected_count=3,
            context="case 1",
        )


def test_require_specialist_payload_accepts_expected_list():
    from utils.utils import require_specialist_payload

    assert require_specialist_payload(
        {"top_k_specialists": ["Neurology", "Cardiology", "Genetics"]},
        expected_count=3,
        context="case 1",
    ) == ["Neurology", "Cardiology", "Genetics"]


def test_require_final_diagnosis_message_rejects_missing_diagnosis():
    from utils.utils import NonRetryableCaseError, require_final_diagnosis_message

    with pytest.raises(NonRetryableCaseError, match="No final diagnosis JSON found"):
        require_final_diagnosis_message([], context="case 2")


def test_require_final_diagnosis_message_accepts_latest_diagnosis():
    from utils.utils import require_final_diagnosis_message

    message = require_final_diagnosis_message(
        [
            {"content": '{"Most Likely Diagnosis": "A"}'},
            {"content": '{"Most Likely Diagnosis": "B"}'},
        ],
        context="case 2",
    )

    assert message == '{"Most Likely Diagnosis": "B"}'
