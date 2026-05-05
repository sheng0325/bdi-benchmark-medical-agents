"""Parallel GT BDI extraction script with incremental saving."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, ".")

from bdi_bench.gt_bdi_extractor import (
    _parse_case_from_bdi_cases,
    _extract_gt_bdi_single_case,
)
from bdi_bench.io_utils import iter_jsonl, append_jsonl, ensure_parent_dir
from bdi_bench.llm_client import load_llm_config_by_tag

BATCH_SIZE = 20
MAX_WORKERS = 8
CHECKPOINT_INTERVAL = 20


def load_existing_keys(output_path):
    keys = set()
    try:
        for row in iter_jsonl(output_path):
            keys.add("{}|{}".format(row.get("case_id"), row.get("stage")))
    except Exception:
        pass
    return keys


def main():
    bdi_cases_path = "data/bdi_cases.jsonl"
    output_path = "output/gt_bdi/gt_bdi.jsonl"
    config_list_path = "configs/config_list.json"
    model_tag = "siliconflow-deepseek-v3.2"
    max_beliefs = 20
    temperature = 0.0

    ensure_parent_dir(output_path)

    model_cfg = load_llm_config_by_tag(
        tag=model_tag,
        config_list_path=config_list_path,
        temperature=temperature,
        max_output_tokens=2000,
    )

    existing_keys = load_existing_keys(output_path)
    print("Already extracted: {} records".format(len(existing_keys)), flush=True)

    all_cases = list(iter_jsonl(bdi_cases_path))
    print("Total cases in source: {}".format(len(all_cases)), flush=True)

    pending = []
    for case in all_cases:
        case_data = _parse_case_from_bdi_cases(case)
        key = "{}|{}".format(case_data.get("case_id"), case_data.get("stage"))
        if key not in existing_keys:
            pending.append(case_data)

    print("Pending extraction: {}".format(len(pending)), flush=True)
    if not pending:
        print("Nothing to do.")
        return

    extracted_count = 0
    failed_count = 0
    start_time = time.time()
    lock_counter = {"extracted": 0, "failed": 0}

    def process_one(case_data):
        gt_bdi, meta = _extract_gt_bdi_single_case(
            case_data=case_data,
            model_cfg=model_cfg,
            max_beliefs=max_beliefs,
        )
        return case_data, gt_bdi, meta

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_one, cd): cd for cd in pending}

        for future in as_completed(futures):
            case_data, gt_bdi, meta = future.result()
            if gt_bdi is not None:
                append_jsonl(output_path, gt_bdi)
                lock_counter["extracted"] += 1
            else:
                lock_counter["failed"] += 1
                case_id = case_data.get("case_id", "?")
                stage = case_data.get("stage", "?")
                err = meta.get("error_type", "?")
                print(
                    "  FAILED: {}|{} error={}".format(case_id, stage, err), flush=True
                )

            total_done = lock_counter["extracted"] + lock_counter["failed"]
            if total_done % CHECKPOINT_INTERVAL == 0:
                elapsed = time.time() - start_time
                rate = total_done / elapsed if elapsed > 0 else 0
                remaining = len(pending) - total_done
                eta = remaining / rate if rate > 0 else 0
                print(
                    "Progress: {}/{} extracted, {} failed | {:.1f}/s | ETA: {:.0f}s".format(
                        lock_counter["extracted"],
                        len(pending),
                        lock_counter["failed"],
                        rate,
                        eta,
                    ),
                    flush=True,
                )

    elapsed = time.time() - start_time
    summary = {
        "model_tag": model_tag,
        "model": model_cfg.model,
        "total_pending": len(pending),
        "extracted": lock_counter["extracted"],
        "failed": lock_counter["failed"],
        "elapsed_sec": round(elapsed, 1),
        "rate_per_sec": round(len(pending) / elapsed, 2) if elapsed > 0 else 0,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
