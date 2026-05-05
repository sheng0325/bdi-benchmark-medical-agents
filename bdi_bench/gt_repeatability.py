"""Repeatability metrics for repeated GT extraction runs."""

from __future__ import annotations

import argparse
import json
from difflib import SequenceMatcher
from itertools import combinations
from statistics import mean
from typing import Dict, Iterable, List, Sequence, Tuple

from .io_utils import iter_jsonl, write_json, write_jsonl


def _normalize_text(text: str) -> str:
    return " ".join((text or "").lower().split())


def _jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    a = set(left)
    b = set(right)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def summarize_repeatability(case_id: str, stage: str, runs: Sequence[Dict]) -> Dict:
    belief_sets = [
        {_normalize_text(item.get("text", "")) for item in (row.get("gt_beliefs") or []) if item.get("text")}
        for row in runs
    ]
    evidence_sets = [
        {
            "{}|{}".format(_normalize_text(item.get("text", "")), evidence_id)
            for item in (row.get("gt_beliefs") or [])
            for evidence_id in (item.get("evidence_ids") or [])
            if item.get("text") and evidence_id
        }
        for row in runs
    ]
    desire_sets = [
        {_normalize_text(item.get("text", "")) for item in (row.get("gt_desires") or []) if item.get("text")}
        for row in runs
    ]
    intention_sequences = [
        [str(item.get("intention_label") or "") for item in (row.get("gt_intentions") or [])]
        for row in runs
    ]

    belief_scores: List[float] = []
    evidence_scores: List[float] = []
    desire_scores: List[float] = []
    intention_scores: List[float] = []
    for i, j in combinations(range(len(runs)), 2):
        belief_scores.append(_jaccard(belief_sets[i], belief_sets[j]))
        evidence_scores.append(_jaccard(evidence_sets[i], evidence_sets[j]))
        desire_scores.append(_jaccard(desire_sets[i], desire_sets[j]))
        intention_scores.append(
            SequenceMatcher(a=intention_sequences[i], b=intention_sequences[j]).ratio()
        )

    return {
        "case_id": case_id,
        "stage": stage,
        "repeat_k": len(runs),
        "belief_set_similarity": round(mean(belief_scores), 6) if belief_scores else 1.0,
        "evidence_edge_similarity": round(mean(evidence_scores), 6) if evidence_scores else 1.0,
        "desire_set_similarity": round(mean(desire_scores), 6) if desire_scores else 1.0,
        "intention_sequence_similarity": round(mean(intention_scores), 6) if intention_scores else 1.0,
    }


def summarize_repeatability_jsonl(
    repeat_paths: Sequence[str],
    case_output_path: str,
    summary_output_path: str,
) -> Dict:
    by_key: Dict[Tuple[str, str], List[Dict]] = {}
    for path in repeat_paths:
        for row in iter_jsonl(path):
            key = (str(row.get("case_id") or ""), str(row.get("stage") or ""))
            by_key.setdefault(key, []).append(row)

    case_rows = [
        summarize_repeatability(case_id=case_id, stage=stage, runs=runs)
        for (case_id, stage), runs in sorted(by_key.items())
    ]
    summary = {
        "cases": len(case_rows),
        "repeat_k": len(repeat_paths),
        "mean_belief_set_similarity": round(mean([row["belief_set_similarity"] for row in case_rows]), 6)
        if case_rows
        else 0.0,
        "mean_evidence_edge_similarity": round(mean([row["evidence_edge_similarity"] for row in case_rows]), 6)
        if case_rows
        else 0.0,
        "mean_desire_set_similarity": round(mean([row["desire_set_similarity"] for row in case_rows]), 6)
        if case_rows
        else 0.0,
        "mean_intention_sequence_similarity": round(
            mean([row["intention_sequence_similarity"] for row in case_rows]), 6
        )
        if case_rows
        else 0.0,
    }
    write_jsonl(case_output_path, case_rows)
    write_json(summary_output_path, summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize repeated GT extraction runs.")
    parser.add_argument("--repeat_paths", nargs="+", required=True)
    parser.add_argument("--case_output", required=True)
    parser.add_argument("--summary_output", required=True)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    summary = summarize_repeatability_jsonl(
        repeat_paths=args.repeat_paths,
        case_output_path=args.case_output,
        summary_output_path=args.summary_output,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
