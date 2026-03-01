"""Convert raw cases into BDI case records with sentence-level evidence bank."""

import statistics
from typing import Dict, List, Optional, Tuple

from .constants import DEFAULT_SECTIONS, FOLLOW_UP_GOALS, INITAL_GOALS
from .io_utils import read_json, write_jsonl
from .text_utils import (
    normalize_ws,
    parse_embedded_json_object,
    sentence_split_with_spans,
    split_long_sentence_with_spans,
)


def _stage_goal_template(stage: str) -> List[str]:
    if stage == "inital":
        return INITAL_GOALS[:]
    return FOLLOW_UP_GOALS[:]


def _build_input_sections(section_obj: Dict) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for sec in DEFAULT_SECTIONS:
        value = section_obj.get(sec)
        out[sec] = normalize_ws(value) if isinstance(value, str) and normalize_ws(value) else None
    return out


def _build_evidence_bank(
    case_id: str,
    stage: str,
    input_sections: Dict[str, Optional[str]],
    max_sentence_chars: int = 220,
) -> Tuple[List[Dict], Dict[str, int]]:
    bank: List[Dict] = []
    stats = {
        "duplicate_removed": 0,
        "long_sentence_split_count": 0,
        "short_sentence_merged_count": 0,
        "short_sentence_dropped_count": 0,
    }
    seen_sentence_keys = set()
    for sec in DEFAULT_SECTIONS:
        text = input_sections.get(sec)
        if not text:
            continue
        sent_idx = 0
        section_candidates: List[Tuple[str, int, int]] = []
        for sentence, start, end in sentence_split_with_spans(text):
            parts = split_long_sentence_with_spans(sentence, start=start, end=end, max_chars=max_sentence_chars)
            if len(parts) > 1:
                stats["long_sentence_split_count"] += (len(parts) - 1)
            section_candidates.extend(parts)

        merged_candidates: List[Tuple[str, int, int]] = []
        for part_text, part_start, part_end in section_candidates:
            sent_norm = normalize_ws(part_text)
            if not sent_norm:
                continue
            if len(sent_norm) < 20:
                if merged_candidates:
                    prev_text, prev_start, prev_end = merged_candidates[-1]
                    combined = normalize_ws("{} {}".format(prev_text, sent_norm))
                    if len(combined) <= max_sentence_chars:
                        merged_candidates[-1] = (combined, prev_start, max(prev_end, part_end))
                        stats["short_sentence_merged_count"] += 1
                        continue
                stats["short_sentence_dropped_count"] += 1
                continue
            merged_candidates.append((sent_norm, part_start, part_end))

        for sent_norm, part_start, part_end in merged_candidates:
            sentence_key = sent_norm.lower()
            if sentence_key in seen_sentence_keys:
                stats["duplicate_removed"] += 1
                continue
            seen_sentence_keys.add(sentence_key)
            evidence_id = "case:{}:{}:{}:{}".format(case_id, stage, sec.replace(" ", "_"), sent_idx)
            bank.append(
                {
                    "evidence_id": evidence_id,
                    "section": sec,
                    "sentence_text": sent_norm,
                    "char_start": part_start,
                    "char_end": part_end,
                    "source_field": sec,
                }
            )
            sent_idx += 1
    return bank, stats


def convert_cases(input_path: str, output_path: str) -> Dict:
    raw = read_json(input_path)
    cases = raw.get("Cases", [])
    rows: List[Dict] = []

    sentence_lengths: List[int] = []
    total_sections = 0
    empty_sections = 0
    parse_errors = 0
    duplicate_removed_total = 0
    long_sentence_split_total = 0
    zero_evidence_bank_record_count = 0
    short_sentence_merged_total = 0
    short_sentence_dropped_total = 0

    for case in cases:
        case_id = str(case.get("Case URL"))
        ground_truth = case.get("Final Name")
        case_type = case.get("Type")
        for stage, source_field in [("inital", "Initial Presentation"), ("follow_up", "Follow-up Presentation")]:
            payload = case.get(source_field, "")
            parsed, err = parse_embedded_json_object(payload if isinstance(payload, str) else "")
            if err:
                parse_errors += 1
                parsed = {}

            input_sections = _build_input_sections(parsed or {})
            evidence_bank, bank_stats = _build_evidence_bank(case_id, stage, input_sections)
            duplicate_removed_total += int(bank_stats.get("duplicate_removed") or 0)
            long_sentence_split_total += int(bank_stats.get("long_sentence_split_count") or 0)
            short_sentence_merged_total += int(bank_stats.get("short_sentence_merged_count") or 0)
            short_sentence_dropped_total += int(bank_stats.get("short_sentence_dropped_count") or 0)
            if not evidence_bank:
                zero_evidence_bank_record_count += 1

            for item in evidence_bank:
                sentence_lengths.append(len(item["sentence_text"]))

            for sec in DEFAULT_SECTIONS:
                total_sections += 1
                if not input_sections.get(sec):
                    empty_sections += 1

            rows.append(
                {
                    "case_id": case_id,
                    "stage": stage,
                    "ground_truth": ground_truth,
                    "input_sections": input_sections,
                    "evidence_bank": evidence_bank,
                    "gold_goals": _stage_goal_template(stage),
                    "raw_payload": payload,
                    "parse_error": err,
                    "case_type": case_type,
                }
            )

    write_jsonl(output_path, rows)

    summary = {
        "input_path": input_path,
        "output_path": output_path,
        "total_cases": len(cases),
        "total_stage_records": len(rows),
        "total_evidence_sentences": sum(len(r["evidence_bank"]) for r in rows),
        "median_sentence_length": statistics.median(sentence_lengths) if sentence_lengths else 0,
        "empty_section_ratio": (empty_sections / total_sections) if total_sections else 0.0,
        "parse_error_count": parse_errors,
        "zero_evidence_bank_record_count": zero_evidence_bank_record_count,
        "duplicate_sentence_removed_count": duplicate_removed_total,
        "long_sentence_split_count": long_sentence_split_total,
        "short_sentence_merged_count": short_sentence_merged_total,
        "short_sentence_dropped_count": short_sentence_dropped_total,
    }
    return summary
