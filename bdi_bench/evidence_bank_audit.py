"""Quality audit for evidence banks in case records."""

import re
from datetime import datetime, timezone
from typing import Dict, List

from .io_utils import iter_jsonl, write_json


DEFAULT_THRESHOLDS = {
    "parse_error_count_max": 0,
    "zero_evidence_bank_record_count_max": 0,
    "duplicate_sentence_ratio_max": 0.10,
    "short_sentence_ratio_max": 0.05,
    "long_sentence_ratio_max": 0.05,
}

_EVIDENCE_ID_RE = re.compile(r"^case:[^:]+:(inital|follow_up):[A-Za-z0-9_]+:\d+$")


def _safe_rate(num: int, den: int) -> float:
    return (num / den) if den else 0.0


def build_evidence_bank_audit_report(
    cases_path: str,
    output_path: str,
    thresholds: Dict[str, float] = None,
) -> Dict:
    limits = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        limits.update(thresholds)

    rows = list(iter_jsonl(cases_path))
    total_records = len(rows)
    parse_error_count = 0
    zero_bank_count = 0
    malformed_evidence_id_count = 0
    duplicate_sentence_count = 0
    total_evidence_sentences = 0
    short_sentence_count = 0
    long_sentence_count = 0
    invalid_char_span_count = 0

    malformed_samples: List[Dict] = []
    zero_bank_samples: List[Dict] = []

    for row in rows:
        case_id = str(row.get("case_id"))
        stage = str(row.get("stage"))
        if row.get("parse_error"):
            parse_error_count += 1

        evidence_bank = row.get("evidence_bank") or []
        if not evidence_bank:
            zero_bank_count += 1
            if len(zero_bank_samples) < 50:
                zero_bank_samples.append({"case_id": case_id, "stage": stage})
            continue

        total_evidence_sentences += len(evidence_bank)
        seen_eids = set()
        seen_sentences = set()

        for ev in evidence_bank:
            eid = str(ev.get("evidence_id", ""))
            if not _EVIDENCE_ID_RE.match(eid):
                malformed_evidence_id_count += 1
                if len(malformed_samples) < 100:
                    malformed_samples.append(
                        {
                            "case_id": case_id,
                            "stage": stage,
                            "evidence_id": eid,
                        }
                    )
            if eid in seen_eids:
                malformed_evidence_id_count += 1
            seen_eids.add(eid)

            sentence = str(ev.get("sentence_text", "")).strip()
            if len(sentence) < 20:
                short_sentence_count += 1
            if len(sentence) > 220:
                long_sentence_count += 1

            key = sentence.lower()
            if key in seen_sentences:
                duplicate_sentence_count += 1
            seen_sentences.add(key)

            start = ev.get("char_start")
            end = ev.get("char_end")
            if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end <= start:
                invalid_char_span_count += 1

    quality_metrics = {
        "parse_error_count": parse_error_count,
        "zero_evidence_bank_record_count": zero_bank_count,
        "malformed_evidence_id_count": malformed_evidence_id_count,
        "invalid_char_span_count": invalid_char_span_count,
        "duplicate_sentence_ratio": _safe_rate(duplicate_sentence_count, total_evidence_sentences),
        "short_sentence_ratio": _safe_rate(short_sentence_count, total_evidence_sentences),
        "long_sentence_ratio": _safe_rate(long_sentence_count, total_evidence_sentences),
    }

    threshold_pass = {
        "parse_error_count": parse_error_count <= limits["parse_error_count_max"],
        "zero_evidence_bank_record_count": zero_bank_count <= limits["zero_evidence_bank_record_count_max"],
        "duplicate_sentence_ratio": quality_metrics["duplicate_sentence_ratio"] <= limits["duplicate_sentence_ratio_max"],
        "short_sentence_ratio": quality_metrics["short_sentence_ratio"] <= limits["short_sentence_ratio_max"],
        "long_sentence_ratio": quality_metrics["long_sentence_ratio"] <= limits["long_sentence_ratio_max"],
        "evidence_id_and_char_span_valid": malformed_evidence_id_count == 0 and invalid_char_span_count == 0,
    }

    report = {
        "version": "bdi_evidence_bank_quality_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input": {"cases_path": cases_path},
        "totals": {
            "case_stage_records": total_records,
            "evidence_sentences": total_evidence_sentences,
        },
        "quality_metrics": quality_metrics,
        "thresholds": limits,
        "threshold_pass": threshold_pass,
        "overall_pass": all(threshold_pass.values()),
        "samples": {
            "zero_evidence_bank_records": zero_bank_samples,
            "malformed_evidence_ids": malformed_samples,
        },
    }
    write_json(output_path, report)
    return report
