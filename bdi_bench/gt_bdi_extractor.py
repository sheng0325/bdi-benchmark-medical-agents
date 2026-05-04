"""Ground Truth BDI Extractor - Step 1 of the 4-step pipeline.

从 data/bdi_cases.jsonl 中提取 Ground Truth BDI：
- gt_beliefs: 正确诊断应有的临床发现
- gt_desires: 诊断团队应追求的目标
- gt_intentions: 推理流程应有的意图序列
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tqdm import tqdm

from .constants import GT_COMPARISON_DEFAULTS
from .io_utils import iter_jsonl, write_jsonl
from .llm_client import LLMConfig, generate_json, load_llm_config_by_tag
from .prompt_templates import GT_EXTRACT_SYSTEM_PROMPT, build_extract_gt_bdi_prompt


def count_selected_gt_rows(
    bdi_cases_path: str,
    case_ids: Optional[Sequence[str]] = None,
) -> int:
    """Count filtered GT extraction rows (case_id + stage records)."""
    cases = list(iter_jsonl(bdi_cases_path))
    selected_case_ids = {str(case_id) for case_id in (case_ids or []) if str(case_id).strip()}
    if selected_case_ids:
        cases = [case for case in cases if str(case.get("case_id") or "") in selected_case_ids]
    return len(cases)


def _parse_case_from_bdi_cases(bdi_case: Dict) -> Dict[str, Any]:
    """Parse a single case from data/bdi_cases.jsonl format."""
    return {
        "case_id": str(bdi_case.get("case_id") or ""),
        "stage": str(bdi_case.get("stage") or "inital"),
        "ground_truth": str(bdi_case.get("ground_truth") or ""),
        "input_sections": bdi_case.get("input_sections") or {},
        "evidence_bank": bdi_case.get("evidence_bank") or [],
        "gold_goals": bdi_case.get("gold_goals") or [],
    }


def _extract_gt_bdi_single_case(
    case_data: Dict[str, Any],
    model_cfg: LLMConfig,
    max_beliefs: int,
) -> Tuple[Optional[Dict], Dict[str, Any]]:
    """Extract GT BDI for a single case using LLM."""
    case_id = case_data.get("case_id", "")
    stage = case_data.get("stage", "inital")
    ground_truth = case_data.get("ground_truth", "")
    input_sections = case_data.get("input_sections") or {}
    evidence_bank = case_data.get("evidence_bank") or []
    gold_goals = case_data.get("gold_goals") or []

    prompt = build_extract_gt_bdi_prompt(
        case_id=case_id,
        stage=stage,
        ground_truth=ground_truth,
        input_sections=input_sections,
        evidence_bank=evidence_bank,
        gold_goals=gold_goals,
        max_beliefs=max_beliefs,
    )

    result, meta = generate_json(
        prompt=prompt,
        schema_name="gt_bdi_extraction",
        model_cfg=model_cfg,
        system_prompt=GT_EXTRACT_SYSTEM_PROMPT,
    )

    if result is None:
        return None, meta

    gt_bdi = {
        "case_id": case_id,
        "stage": stage,
        "ground_truth": ground_truth,
        "gt_beliefs": result.get("beliefs") or [],
        "gt_desires": result.get("desires") or [],
        "gt_intentions": result.get("intentions") or [],
        "extract_confidence": float(result.get("extract_confidence") or 1.0),
        "extraction_meta": meta,
    }

    return gt_bdi, meta


def extract_gt_bdi_from_cases(
    bdi_cases_path: str,
    output_path: str,
    config_list_path: str,
    model_tag: str,
    max_beliefs: Optional[int] = None,
    temperature: float = 0.0,
    max_output_tokens: int = 2000,
    request_interval_sec: float = 0.0,
    max_retries: int = 5,
    retry_cooldown_initial_sec: float = 30.0,
    retry_cooldown_max_sec: float = 300.0,
    limit: Optional[int] = None,
    skip_existing: bool = True,
    batch_start: int = 0,
    batch_size: int = 0,
    case_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Extract Ground Truth BDI from bdi_cases.jsonl.

    Args:
        bdi_cases_path: Path to data/bdi_cases.jsonl
        output_path: Path to output gt_bdi.jsonl
        config_list_path: Path to configs/config_list.json
        model_tag: Tag to look up in config_list.json
        max_beliefs: Maximum GT beliefs to extract (default from GT_COMPARISON_DEFAULTS)
        temperature: LLM temperature
        max_output_tokens: Max output tokens
        request_interval_sec: Seconds to wait between API requests (anti-throttle)
        limit: Maximum cases to process (for testing)
        skip_existing: Skip cases already in output file
        batch_start: Start index for batch processing (0-based, inclusive)
        batch_size: Number of cases in this batch (0 = all remaining after batch_start)

    Returns:
        Summary dict with extraction stats
    """
    if max_beliefs is None:
        max_beliefs = int(GT_COMPARISON_DEFAULTS.get("gt_max_beliefs", 20))

    model_cfg = load_llm_config_by_tag(
        tag=model_tag,
        config_list_path=config_list_path,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        request_interval_sec=request_interval_sec,
        max_retries=max_retries,
        retry_cooldown_initial_sec=retry_cooldown_initial_sec,
        retry_cooldown_max_sec=retry_cooldown_max_sec,
    )

    existing_ids = set()
    if skip_existing:
        try:
            for row in iter_jsonl(output_path):
                key = "{}|{}".format(row.get("case_id"), row.get("stage"))
                existing_ids.add(key)
        except Exception:
            pass

    cases = list(iter_jsonl(bdi_cases_path))
    selected_case_ids = {str(case_id) for case_id in (case_ids or []) if str(case_id).strip()}
    if selected_case_ids:
        cases = [case for case in cases if str(case.get("case_id") or "") in selected_case_ids]
    original_start = batch_start
    if batch_start > 0:
        cases = cases[batch_start:]
    if batch_size > 0:
        cases = cases[:batch_size]
    if limit:
        cases = cases[:limit]

    extracted = []
    failed = []
    skipped = 0
    llm_calls = 0
    batch_label = os.environ.get("BATCH_ID") or "full"

    for idx, case in enumerate(tqdm(cases, desc="Extracting GT BDI", unit="case")):
        case_data = _parse_case_from_bdi_cases(case)
        case_id = case_data.get("case_id", "")
        stage = case_data.get("stage", "inital")
        key = "{}|{}".format(case_id, stage)

        if skip_existing and key in existing_ids:
            skipped += 1
            continue

        gt_bdi, meta = _extract_gt_bdi_single_case(
            case_data=case_data,
            model_cfg=model_cfg,
            max_beliefs=max_beliefs,
        )
        llm_calls += 1

        if gt_bdi is None:
            failed.append(
                {
                    "case_id": case_id,
                    "stage": stage,
                    "error": meta.get("error_type"),
                }
            )
        else:
            gt_bdi["_original_index"] = original_start + idx
            extracted.append(gt_bdi)
            tqdm.write(
                "[GT BDI][batch {}] 提取成功 {}/{}: case_id={}, stage={}, original_index={}".format(
                    batch_label,
                    len(extracted),
                    len(cases) - skipped,
                    case_id,
                    stage,
                    gt_bdi["_original_index"],
                )
            )
            sys.stdout.flush()

    if extracted:
        write_jsonl(output_path, extracted)

    summary = {
        "input_path": bdi_cases_path,
        "output_path": output_path,
        "model_tag": model_tag,
        "model": model_cfg.model,
        "temperature": temperature,
        "max_beliefs": max_beliefs,
        "max_retries": max_retries,
        "retry_cooldown_initial_sec": retry_cooldown_initial_sec,
        "retry_cooldown_max_sec": retry_cooldown_max_sec,
        "selected_case_ids": len(selected_case_ids),
        "total_cases": len(cases),
        "extracted": len(extracted),
        "failed": len(failed),
        "skipped": skipped,
        "llm_calls": llm_calls,
        "failed_cases": failed[:10],
    }

    return summary


def run_gt_bdi_extraction(
    bdi_cases_path: str = "data/bdi_cases.jsonl",
    output_path: str = "output/gt_bdi/gt_bdi.jsonl",
    config_list_path: str = "configs/config_list.json",
    model_tag: str = "deepseek-chat",
    max_beliefs: Optional[int] = None,
    temperature: float = 0.0,
    request_interval_sec: float = 0.0,
    max_retries: int = 5,
    retry_cooldown_initial_sec: float = 30.0,
    retry_cooldown_max_sec: float = 300.0,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Main entry point for GT BDI extraction.

    Example usage:
        summary = run_gt_bdi_extraction(
            model_tag="deepseek-chat",
            max_beliefs=20,
            temperature=0.0,
        )
    """
    return extract_gt_bdi_from_cases(
        bdi_cases_path=bdi_cases_path,
        output_path=output_path,
        config_list_path=config_list_path,
        model_tag=model_tag,
        max_beliefs=max_beliefs,
        temperature=temperature,
        request_interval_sec=request_interval_sec,
        max_retries=max_retries,
        retry_cooldown_initial_sec=retry_cooldown_initial_sec,
        retry_cooldown_max_sec=retry_cooldown_max_sec,
        limit=limit,
    )
