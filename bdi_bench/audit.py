"""Quality audit for BDI extraction outputs."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Tuple

from .constants import ALLOWED_TRANSITIONS, INTENTION_LABELS, OTHER_INTENTION_LABEL, QUALITY_THRESHOLDS
from .io_utils import iter_jsonl, write_json


REQUIRED_VERIFIED_FIELDS = [
    "run_id",
    "case_id",
    "stage",
    "turn_id",
    "speaker_id",
    "speaker_role",
    "content",
    "model",
    "architecture",
    "beliefs",
    "desires",
    "intentions",
    "extract_confidence",
    "parser_status",
    "belief_support",
    "verified_evidence_ids",
    "verification_score",
    "retry_count",
    "json_repair_applied",
    "error_type",
]


def _schema_valid(row: Dict) -> bool:
    for field in REQUIRED_VERIFIED_FIELDS:
        if field not in row:
            return False
    return True


def _safe_rate(num: float, den: float) -> float:
    return (num / den) if den else 0.0


def build_audit_report(verified_path: str, output_path: str) -> Dict:
    rows = list(iter_jsonl(verified_path))
    total_turns = len(rows)
    schema_valid = 0
    parser_success = 0
    recovered_speaker = 0
    low_confidence_rows = []
    retry_sum = 0
    json_repair_count = 0
    error_type_counter = Counter()

    total_beliefs = 0
    beliefs_with_verified_ids = 0
    beliefs_with_support = 0
    unsupported_count = 0
    belief_raw_total = 0
    belief_kept_total = 0

    intention_other_count = 0
    stage_arch_counter: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    speaker_belief_counter: Dict[str, Counter] = defaultdict(Counter)
    case_belief_counter: Dict[str, Counter] = defaultdict(Counter)
    no_link_belief_samples: List[Dict] = []

    by_run: Dict[str, List[Dict]] = defaultdict(list)

    for row in rows:
        if _schema_valid(row):
            schema_valid += 1
        if row.get("parser_status") == "success":
            parser_success += 1
        if row.get("speaker_id") and row.get("speaker_id") != "Unknown":
            recovered_speaker += 1
        if (row.get("extract_confidence") or 0.0) < 0.5 and len(low_confidence_rows) < 200:
            low_confidence_rows.append(
                {
                    "run_id": row.get("run_id"),
                    "turn_id": row.get("turn_id"),
                    "case_id": row.get("case_id"),
                    "stage": row.get("stage"),
                    "extract_confidence": row.get("extract_confidence"),
                }
            )
        retry_sum += int(row.get("retry_count") or 0)
        if bool(row.get("json_repair_applied")):
            json_repair_count += 1
        if row.get("error_type"):
            error_type_counter[str(row.get("error_type"))] += 1

        stage_arch_key = (str(row.get("stage")), str(row.get("architecture")))
        stage_arch_counter[stage_arch_key]["turns"] += 1

        intents = row.get("intentions") or []
        if intents:
            label = intents[0].get("intention_label")
            if label == OTHER_INTENTION_LABEL:
                intention_other_count += 1
            stage_arch_counter[stage_arch_key]["intentions"] += 1

        beliefs = row.get("beliefs") or []
        belief_raw_total += int(row.get("belief_count_raw") or len(beliefs))
        belief_kept_total += int(row.get("belief_count_kept") or len(beliefs))
        speaker = str(row.get("speaker_id"))

        for b in beliefs:
            total_beliefs += 1
            speaker_belief_counter[speaker]["total_beliefs"] += 1
            case_id = str(row.get("case_id"))
            case_belief_counter[case_id]["total_beliefs"] += 1
            if b.get("belief_support") in {"supported", "partial", "unsupported"}:
                beliefs_with_support += 1
                if b.get("belief_support") == "unsupported":
                    unsupported_count += 1
                    speaker_belief_counter[speaker]["unsupported_beliefs"] += 1
                    case_belief_counter[case_id]["unsupported_beliefs"] += 1
            if b.get("verified_evidence_ids"):
                beliefs_with_verified_ids += 1
                speaker_belief_counter[speaker]["linked_beliefs"] += 1
                case_belief_counter[case_id]["linked_beliefs"] += 1
            else:
                if len(no_link_belief_samples) < 100:
                    no_link_belief_samples.append(
                        {
                            "case_id": case_id,
                            "run_id": row.get("run_id"),
                            "turn_id": row.get("turn_id"),
                            "speaker_id": speaker,
                            "belief_id": b.get("belief_id"),
                            "belief_support": b.get("belief_support"),
                            "belief_text": b.get("text"),
                        }
                    )

        by_run[str(row.get("run_id"))].append(row)

    valid_transitions = 0
    invalid_transitions = 0
    for run_rows in by_run.values():
        run_rows = sorted(run_rows, key=lambda x: int(x.get("turn_id", 0)))
        labels = []
        for rr in run_rows:
            intents = rr.get("intentions") or []
            if not intents:
                continue
            label = intents[0].get("intention_label")
            labels.append(label)
        for i in range(1, len(labels)):
            a = labels[i - 1]
            b = labels[i]
            if a == OTHER_INTENTION_LABEL or b == OTHER_INTENTION_LABEL:
                invalid_transitions += 1
                continue
            if (a, b) in ALLOWED_TRANSITIONS:
                valid_transitions += 1
            else:
                invalid_transitions += 1

    report = {
        "version": "bdi_extraction_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input": {"verified_path": verified_path},
        "totals": {
            "turns": total_turns,
            "beliefs": total_beliefs,
            "runs": len(by_run),
        },
        "quality_metrics": {
            "schema_valid_rate": _safe_rate(schema_valid, total_turns),
            "parser_success_rate": _safe_rate(parser_success, total_turns),
            "speaker_recovery_rate": _safe_rate(recovered_speaker, total_turns),
            "evidence_link_rate": _safe_rate(beliefs_with_verified_ids, total_beliefs),
            "unsupported_belief_computable_rate": _safe_rate(beliefs_with_support, total_beliefs),
            "unsupported_belief_rate": _safe_rate(unsupported_count, total_beliefs),
            "belief_avg_per_turn": _safe_rate(total_beliefs, total_turns),
            "belief_drop_rate": _safe_rate(belief_raw_total - belief_kept_total, belief_raw_total),
            "intention_other_rate": _safe_rate(intention_other_count, total_turns),
            "transition_valid_rate": _safe_rate(valid_transitions, valid_transitions + invalid_transitions),
            "retry_avg_per_turn": _safe_rate(retry_sum, total_turns),
            "json_repair_rate": _safe_rate(json_repair_count, total_turns),
        },
        "thresholds": QUALITY_THRESHOLDS,
        "threshold_pass": {
            "schema_valid_rate": _safe_rate(schema_valid, total_turns) >= QUALITY_THRESHOLDS["schema_valid_rate_min"],
            "evidence_link_rate": _safe_rate(beliefs_with_verified_ids, total_beliefs)
            >= QUALITY_THRESHOLDS["evidence_link_rate_min"],
            "unsupported_belief_computable_rate": _safe_rate(beliefs_with_support, total_beliefs)
            >= QUALITY_THRESHOLDS["unsupported_belief_computable_rate_min"],
        },
        "stratified_turn_counts": {
            "{}|{}".format(stage, arch): dict(counter) for (stage, arch), counter in stage_arch_counter.items()
        },
        "unsupported_rate_by_speaker": {
            speaker: _safe_rate(counter.get("unsupported_beliefs", 0), counter.get("total_beliefs", 0))
            for speaker, counter in speaker_belief_counter.items()
            if counter.get("total_beliefs", 0) > 0
        },
        "evidence_link_rate_by_speaker": {
            speaker: _safe_rate(counter.get("linked_beliefs", 0), counter.get("total_beliefs", 0))
            for speaker, counter in speaker_belief_counter.items()
            if counter.get("total_beliefs", 0) > 0
        },
        "evidence_link_rate_by_case_top_low": sorted(
            [
                {
                    "case_id": case_id,
                    "beliefs": counter.get("total_beliefs", 0),
                    "evidence_link_rate": _safe_rate(counter.get("linked_beliefs", 0), counter.get("total_beliefs", 0)),
                    "unsupported_belief_rate": _safe_rate(
                        counter.get("unsupported_beliefs", 0), counter.get("total_beliefs", 0)
                    ),
                }
                for case_id, counter in case_belief_counter.items()
                if counter.get("total_beliefs", 0) > 0
            ],
            key=lambda x: x["evidence_link_rate"],
        )[:20],
        "no_link_belief_samples": no_link_belief_samples,
        "low_confidence_samples": low_confidence_rows,
        "error_type_counts": dict(error_type_counter),
    }

    write_json(output_path, report)
    return report
