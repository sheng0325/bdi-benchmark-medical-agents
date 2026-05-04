"""Ground-truth evidence cluster extraction for cluster-aware BDI benchmark v2."""

from __future__ import annotations

import argparse
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tqdm import tqdm

from .constants import DESIRE_TYPES, INTENTION_LABELS, OTHER_INTENTION_LABEL
from .gt_bdi_extractor import _parse_case_from_bdi_cases
from .io_utils import iter_jsonl, write_jsonl
from .llm_client import LLMConfig, generate_json, load_llm_config_by_tag
from .prompt_templates import (
    GT_EXTRACT_SYSTEM_PROMPT,
    build_extract_gt_cluster_prompt,
)


_IMPORTANCE_VALUES = {"critical", "major", "minor"}
_PRIORITY_VALUES = {"high", "medium", "low"}


def _normalize_cluster_id(case_id: str, stage: str, clinical_meaning: str) -> str:
    tokens = re.findall(r"[a-zA-Z0-9]+", clinical_meaning.lower())
    slug = "_".join(tokens)[:36] if tokens else "empty"
    return "cluster:{}:{}:{}".format(case_id, stage, slug)


def _normalize_cluster(
    cluster: Dict[str, Any],
    case_id: str,
    stage: str,
    valid_evidence_ids: Sequence[str],
) -> Optional[Dict[str, Any]]:
    clinical_meaning = str(cluster.get("clinical_meaning") or "").strip()
    if not clinical_meaning:
        return None

    valid_set = {str(item) for item in valid_evidence_ids if str(item).strip()}
    evidence_ids: List[str] = []
    for item in cluster.get("evidence_ids") or []:
        text = str(item).strip()
        if text and text in valid_set and text not in evidence_ids:
            evidence_ids.append(text)

    atomic_findings: List[str] = []
    for item in cluster.get("atomic_findings") or []:
        text = str(item).strip()
        if text and text not in atomic_findings:
            atomic_findings.append(text)

    expected_handling: List[str] = []
    for item in cluster.get("expected_handling") or []:
        text = str(item).strip()
        if text and text not in expected_handling:
            expected_handling.append(text)

    importance = str(cluster.get("importance") or "major").strip().lower()
    if importance not in _IMPORTANCE_VALUES:
        importance = "major"

    return {
        "cluster_id": _normalize_cluster_id(case_id, stage, clinical_meaning),
        "clinical_meaning": clinical_meaning,
        "evidence_ids": evidence_ids,
        "atomic_findings": atomic_findings,
        "expected_handling": expected_handling,
        "importance": importance,
    }


def _normalize_gt_desire(
    desire: Dict[str, Any],
    case_id: str,
    stage: str,
    desire_idx: int,
    valid_cluster_ids: Sequence[str],
) -> Optional[Dict[str, Any]]:
    text = str(desire.get("text") or "").strip()
    if not text:
        return None

    desire_type = str(desire.get("desire_type") or "other").strip().lower()
    if desire_type not in DESIRE_TYPES:
        desire_type = "other"

    priority = str(desire.get("priority") or "medium").strip().lower()
    if priority not in _PRIORITY_VALUES:
        priority = "medium"

    valid_cluster_set = {str(item) for item in valid_cluster_ids if str(item).strip()}
    target_cluster_ids: List[str] = []
    for item in desire.get("target_cluster_ids") or []:
        cluster_id = str(item).strip()
        if cluster_id and cluster_id in valid_cluster_set and cluster_id not in target_cluster_ids:
            target_cluster_ids.append(cluster_id)

    return {
        "desire_id": "gt_desire:{}:{}:d{}".format(case_id, stage, desire_idx),
        "text": text,
        "desire_type": desire_type,
        "priority": priority,
        "target_cluster_ids": target_cluster_ids,
    }


def _normalize_gt_intention(
    intention: Dict[str, Any],
    intention_idx: int,
) -> Optional[Dict[str, Any]]:
    label = str(intention.get("intention_label") or "").strip()
    if not label:
        return None
    if label not in INTENTION_LABELS:
        label = OTHER_INTENTION_LABEL

    return {
        "intention_index": intention_idx,
        "intention_label": label,
        "rationale_short": str(intention.get("rationale_short") or "").strip(),
    }


def _extract_gt_clusters_single_case(
    case_data: Dict[str, Any],
    model_cfg: LLMConfig,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    case_id = str(case_data.get("case_id") or "")
    stage = str(case_data.get("stage") or "inital")
    ground_truth = str(case_data.get("ground_truth") or "")
    input_sections = case_data.get("input_sections") or {}
    evidence_bank = case_data.get("evidence_bank") or []
    gold_goals = case_data.get("gold_goals") or []

    prompt = build_extract_gt_cluster_prompt(
        case_id=case_id,
        stage=stage,
        ground_truth=ground_truth,
        input_sections=input_sections,
        evidence_bank=evidence_bank,
        gold_goals=gold_goals,
    )

    result, meta = generate_json(
        prompt=prompt,
        schema_name="gt_cluster_extraction",
        model_cfg=model_cfg,
        system_prompt=GT_EXTRACT_SYSTEM_PROMPT,
    )
    if result is None:
        return None, meta

    valid_evidence_ids = [str(ev.get("evidence_id") or "") for ev in evidence_bank]
    clusters: List[Dict[str, Any]] = []
    for cluster in result.get("gt_evidence_clusters") or []:
        if not isinstance(cluster, dict):
            continue
        normalized = _normalize_cluster(cluster, case_id, stage, valid_evidence_ids)
        if normalized is None:
            continue
        if normalized["cluster_id"] in {item["cluster_id"] for item in clusters}:
            continue
        clusters.append(normalized)

    valid_cluster_ids = [str(cluster.get("cluster_id") or "") for cluster in clusters]
    gt_desires: List[Dict[str, Any]] = []
    for desire in result.get("gt_desires") or []:
        if not isinstance(desire, dict):
            continue
        normalized_desire = _normalize_gt_desire(
            desire=desire,
            case_id=case_id,
            stage=stage,
            desire_idx=len(gt_desires),
            valid_cluster_ids=valid_cluster_ids,
        )
        if normalized_desire is not None:
            gt_desires.append(normalized_desire)

    gt_intentions: List[Dict[str, Any]] = []
    for intention in result.get("gt_intentions") or []:
        if not isinstance(intention, dict):
            continue
        normalized_intention = _normalize_gt_intention(
            intention=intention,
            intention_idx=len(gt_intentions),
        )
        if normalized_intention is not None:
            gt_intentions.append(normalized_intention)

    row = {
        "case_id": case_id,
        "stage": stage,
        "ground_truth": ground_truth,
        "gt_evidence_clusters": clusters,
        "gt_desires": gt_desires,
        "gt_intentions": gt_intentions,
        "extract_confidence": float(result.get("extract_confidence") or 1.0),
        "extraction_meta": meta,
    }
    return row, meta


def extract_gt_clusters_from_cases(
    bdi_cases_path: str,
    output_path: str,
    config_list_path: str,
    model_tag: str,
    temperature: float = 0.0,
    max_output_tokens: int = 2000,
    max_output_tokens_cap: Optional[int] = None,
    request_interval_sec: float = 0.0,
    max_retries: int = 5,
    retry_cooldown_initial_sec: float = 30.0,
    retry_cooldown_max_sec: float = 300.0,
    limit: Optional[int] = None,
    skip_existing: bool = True,
    batch_start: int = 0,
    batch_size: int = 0,
    case_ids: Optional[Sequence[str]] = None,
    stage_filter: str = "",
) -> Dict[str, Any]:
    model_cfg = load_llm_config_by_tag(
        tag=model_tag,
        config_list_path=config_list_path,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        max_output_tokens_cap=max_output_tokens_cap,
        request_interval_sec=request_interval_sec,
        max_retries=max_retries,
        retry_cooldown_initial_sec=retry_cooldown_initial_sec,
        retry_cooldown_max_sec=retry_cooldown_max_sec,
    )

    existing_ids = set()
    if skip_existing:
        try:
            for row in iter_jsonl(output_path):
                existing_ids.add("{}|{}".format(row.get("case_id"), row.get("stage")))
        except Exception:
            pass

    cases = list(iter_jsonl(bdi_cases_path))
    selected_case_ids = {str(case_id) for case_id in (case_ids or []) if str(case_id).strip()}
    if selected_case_ids:
        cases = [case for case in cases if str(case.get("case_id") or "") in selected_case_ids]
    stage_filter = str(stage_filter or "").strip()
    if stage_filter:
        cases = [case for case in cases if str(case.get("stage") or "inital") == stage_filter]
    if batch_start > 0:
        cases = cases[batch_start:]
    if batch_size > 0:
        cases = cases[:batch_size]
    if limit:
        cases = cases[:limit]

    extracted: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    skipped = 0
    cluster_count = 0
    desire_count = 0
    intention_count = 0

    for idx, case in enumerate(tqdm(cases, desc="Extracting GT clusters", unit="case")):
        case_data = _parse_case_from_bdi_cases(case)
        key = "{}|{}".format(case_data.get("case_id"), case_data.get("stage"))
        if skip_existing and key in existing_ids:
            skipped += 1
            continue

        row, meta = _extract_gt_clusters_single_case(case_data=case_data, model_cfg=model_cfg)
        if row is None:
            failed.append(
                {
                    "case_id": case_data.get("case_id"),
                    "stage": case_data.get("stage"),
                    "error": meta.get("error_type"),
                }
            )
            continue

        row["_original_index"] = batch_start + idx
        cluster_count += len(row.get("gt_evidence_clusters") or [])
        desire_count += len(row.get("gt_desires") or [])
        intention_count += len(row.get("gt_intentions") or [])
        extracted.append(row)

    if extracted:
        write_jsonl(output_path, extracted)

    return {
        "input_path": bdi_cases_path,
        "output_path": output_path,
        "model_tag": model_tag,
        "model": model_cfg.model,
        "temperature": temperature,
        "selected_case_ids": len(selected_case_ids),
        "stage_filter": stage_filter,
        "total_cases": len(cases),
        "extracted": len(extracted),
        "failed": len(failed),
        "skipped": skipped,
        "cluster_count": cluster_count,
        "desire_count": desire_count,
        "intention_count": intention_count,
        "failed_cases": failed[:10],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract GT evidence clusters for benchmark v2.")
    parser.add_argument("--bdi_cases_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--config_list_path", required=True)
    parser.add_argument("--model_tag", required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_output_tokens", type=int, default=2000)
    parser.add_argument("--max_output_tokens_cap", type=int, default=0)
    parser.add_argument("--request_interval_sec", type=float, default=0.0)
    parser.add_argument("--max_retries", type=int, default=5)
    parser.add_argument("--retry_cooldown_initial_sec", type=float, default=30.0)
    parser.add_argument("--retry_cooldown_max_sec", type=float, default=300.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip_existing", type=int, default=1)
    parser.add_argument("--batch_start", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=0)
    parser.add_argument("--case_ids_file", default="")
    parser.add_argument("--stage_filter", default="")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    case_ids = None
    if args.case_ids_file:
        with open(args.case_ids_file, "r", encoding="utf-8") as f:
            case_ids = [line.strip() for line in f if line.strip()]

    summary = extract_gt_clusters_from_cases(
        bdi_cases_path=args.bdi_cases_path,
        output_path=args.output_path,
        config_list_path=args.config_list_path,
        model_tag=args.model_tag,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        max_output_tokens_cap=args.max_output_tokens_cap if args.max_output_tokens_cap > 0 else None,
        request_interval_sec=args.request_interval_sec,
        max_retries=args.max_retries,
        retry_cooldown_initial_sec=args.retry_cooldown_initial_sec,
        retry_cooldown_max_sec=args.retry_cooldown_max_sec,
        limit=args.limit if args.limit > 0 else None,
        skip_existing=bool(args.skip_existing),
        batch_start=args.batch_start,
        batch_size=args.batch_size,
        case_ids=case_ids,
        stage_filter=args.stage_filter,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
