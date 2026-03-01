import json

from bdi_bench.text_utils import parse_embedded_json_object


def test_parse_embedded_json_object_handles_prefixed_double_encoded_json() -> None:
    payload_obj = {
        "Basic Information": "25-year-old woman.",
        "Clinical Presentation": "Gross hematuria with acute kidney injury.",
        "Physical Examination": "No edema.",
        "Past Medical History": "None notable.",
        "Initial Test Results": "Urinalysis showed blood 4+.",
    }
    wrapped = 'Here is the restructured and anonymized medical information in JSON format:\n\n{}'.format(
        json.dumps(payload_obj, ensure_ascii=False)
    )
    payload = json.dumps(wrapped, ensure_ascii=False)

    parsed, err = parse_embedded_json_object(payload)
    assert err is None
    assert parsed is not None
    assert parsed["Basic Information"] == "25-year-old woman."


def test_parse_embedded_json_object_recovers_invalid_control_characters_in_strings() -> None:
    broken_obj_text = (
        '{\n'
        '  "Basic Information": "patient",\n'
        '  "Clinical Presentation": "line1\nline2 with unescaped newline",\n'
        '  "Physical Examination": "normal",\n'
        '  "Past Medical History": "none",\n'
        '  "Initial Test Results": "normal"\n'
        '}'
    )
    payload = json.dumps(broken_obj_text, ensure_ascii=False)

    parsed, err = parse_embedded_json_object(payload)
    assert err is None
    assert parsed is not None
    assert "line1" in parsed["Clinical Presentation"]
