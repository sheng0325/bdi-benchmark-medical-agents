"""Human-vs-LLM calibration metrics for BDI extraction quality."""

import json
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .io_utils import iter_jsonl, write_json, write_jsonl


def _cohen_kappa(y_true: List[str], y_pred: List[str]) -> Optional[float]:
    if not y_true or len(y_true) != len(y_pred):
        return None
    n = len(y_true)
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return None
    po = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    p_true = {lb: y_true.count(lb) / n for lb in labels}
    p_pred = {lb: y_pred.count(lb) / n for lb in labels}
    pe = sum(p_true[lb] * p_pred[lb] for lb in labels)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def _macro_f1(y_true: List[str], y_pred: List[str]) -> Optional[float]:
    if not y_true or len(y_true) != len(y_pred):
        return None
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return None
    f1s = []
    for lb in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lb and p == lb)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lb and p == lb)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lb and p != lb)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        f1s.append(f1)
    return sum(f1s) / len(f1s)


def _support_pr(y_true: List[str], y_pred: List[str]) -> Dict[str, Optional[float]]:
    # Positive means evidence-supported belief: supported or partial.
    pos = {"supported", "partial"}
    tp = sum(1 for t, p in zip(y_true, y_pred) if t in pos and p in pos)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t not in pos and p in pos)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t in pos and p not in pos)
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    return {"support_precision": precision, "support_recall": recall}


def _pred_desire_type(row: Dict) -> Optional[str]:
    desires = row.get("desires") or []
    if not desires:
        return None
    return desires[0].get("desire_type")


def _pred_intention(row: Dict) -> Optional[str]:
    intents = row.get("intentions") or []
    if not intents:
        return None
    return intents[0].get("intention_label")


def run_human_calibration(
    human_labels_path: str,
    predicted_verified_path: str,
    output_report_path: str,
    output_disagreement_path: str,
) -> Dict:
    pred_index: Dict[Tuple[str, str, int], Dict] = {}
    for row in iter_jsonl(predicted_verified_path):
        key = (str(row.get("case_id")), str(row.get("stage")), int(row.get("turn_id")))
        pred_index[key] = row

    tasks = {
        "intention_label": {"y_true": [], "y_pred": []},
        "belief_support": {"y_true": [], "y_pred": []},
        "desire_type": {"y_true": [], "y_pred": []},
    }

    disagreements: List[Dict] = []
    matched = 0
    missing = 0

    for h in iter_jsonl(human_labels_path):
        key = (str(h.get("case_id")), str(h.get("stage")), int(h.get("turn_id")))
        pred = pred_index.get(key)
        if pred is None:
            missing += 1
            continue
        matched += 1

        pred_vals = {
            "intention_label": _pred_intention(pred),
            "belief_support": pred.get("belief_support"),
            "desire_type": _pred_desire_type(pred),
        }
        human_vals = {
            "intention_label": h.get("intention_label"),
            "belief_support": h.get("belief_support"),
            "desire_type": h.get("desire_type"),
        }

        for task in tasks.keys():
            ht = human_vals.get(task)
            pt = pred_vals.get(task)
            if ht is None or pt is None:
                continue
            tasks[task]["y_true"].append(str(ht))
            tasks[task]["y_pred"].append(str(pt))
            if str(ht) != str(pt):
                disagreements.append(
                    {
                        "case_id": key[0],
                        "stage": key[1],
                        "turn_id": key[2],
                        "task": task,
                        "human": str(ht),
                        "pred": str(pt),
                    }
                )

    results = {"matched_rows": matched, "missing_rows": missing, "tasks": {}}

    for task, data in tasks.items():
        y_true = data["y_true"]
        y_pred = data["y_pred"]
        kappa = _cohen_kappa(y_true, y_pred)
        macro_f1 = _macro_f1(y_true, y_pred)
        task_result = {
            "n": len(y_true),
            "cohen_kappa": kappa,
            "macro_f1": macro_f1,
        }
        if task == "belief_support":
            task_result.update(_support_pr(y_true, y_pred))
        results["tasks"][task] = task_result

    write_json(output_report_path, results)
    write_jsonl(output_disagreement_path, disagreements)
    return results

