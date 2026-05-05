"""Compute case-level and aggregate BDI metrics from agent-dialogue traces.

实现目标：
1) 严格按 docs/bdi_metrics_formulas.md 计算 16 项指标
2) 处理边界场景（T<2、熵分母为 0、空集合 Jaccard）
3) 输出 case-level + 分组汇总（architecture|stage|model）
"""

import math
from collections import Counter, defaultdict
from statistics import mean, pstdev
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from .agent_turns import agent_dialogue_turns
from .constants import INTENTION_LABELS
from .io_utils import iter_jsonl, write_json, write_jsonl
from .text_utils import make_concept_id


METRIC_KEYS: List[str] = [
    "EC",
    "BV",
    "BR",
    "DC",
    "DCR",
    "DS",
    "DD",
    "GC",
    "IT",
    "IP",
    "ID_H",
    "PSE",
    "HC",
    "PB",
    "NAPP",
    "SBO",
]


def _safe_div(num: float, den: float) -> float:
    """防止除零：分母为 0 时返回 0。"""
    return (num / den) if den else 0.0


def _jaccard(a: Set[str], b: Set[str]) -> float:
    """Jaccard，相容文档定义：空并集时返回 1。"""
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / float(len(union))


def _normalized_entropy_from_counts(counter: Counter) -> float:
    """归一化熵：H / ln(K)，当 K<=1 时按规则返回 0。"""
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    k = len([v for v in counter.values() if v > 0])
    if k <= 1:
        return 0.0
    entropy = 0.0
    for v in counter.values():
        if v <= 0:
            continue
        p = v / float(total)
        entropy -= p * math.log(p)
    return _safe_div(entropy, math.log(k))


def _intention_distribution(
    labels: Sequence[str], label_set: Sequence[str]
) -> Dict[str, float]:
    """计算 intention 分布向量 p_l。"""
    total = len(labels)
    if total == 0:
        return {label: 0.0 for label in label_set}
    counter = Counter(labels)
    return {label: _safe_div(counter.get(label, 0), total) for label in label_set}


def _segment_count(labels: Sequence[str]) -> int:
    """统计连续同标签片段数 m，用于 IP=T/m。"""
    if not labels:
        return 0
    seg = 1
    for i in range(1, len(labels)):
        if labels[i] != labels[i - 1]:
            seg += 1
    return seg


def _supported_belief_sets(turn: Dict) -> Tuple[Set[str], Set[str]]:
    """抽取单 turn 的支持 belief 概念集合与证据集合。"""
    concepts: Set[str] = set()
    evidence_ids: Set[str] = set()
    bdi = turn.get("bdi_state") or {}
    beliefs = bdi.get("beliefs_supported") or []
    for belief in beliefs:
        concept_id = str(belief.get("concept_id") or "").strip()
        if concept_id:
            concepts.add(concept_id)
        for eid in belief.get("evidence_ids") or []:
            if isinstance(eid, str) and eid:
                evidence_ids.add(eid)
    return concepts, evidence_ids


def _desire_sets(turn: Dict) -> Tuple[Set[str], Counter]:
    """抽取单 turn 的 desire 概念集合与 desire_type 频次。"""
    concept_ids: Set[str] = set()
    desire_types: Counter = Counter()
    desires = (turn.get("bdi_state") or {}).get("desires") or []
    for d in desires:
        cid = str(d.get("concept_id") or "").strip()
        if not cid:
            cid = make_concept_id(str(d.get("text") or ""))
        if cid:
            concept_ids.add(cid)
        dtype = str(d.get("desire_type") or "other")
        desire_types[dtype] += 1
    return concept_ids, desire_types


def _unresolved_set(turn: Dict) -> Set[str]:
    """把 unresolved disagreements 映射到概念 ID，便于跨 turn 比较。"""
    unresolved = (turn.get("conflict_state") or {}).get(
        "unresolved_disagreements"
    ) or []
    out: Set[str] = set()
    for item in unresolved:
        text = str(item).strip()
        if text:
            out.add(make_concept_id(text))
    return out


def _compute_case_metrics(trace: Dict) -> Dict:
    """计算单 case 的全部 16 指标。"""
    turns = sorted(
        agent_dialogue_turns(trace.get("turns") or []),
        key=lambda x: int(x.get("turn_id") or 0),
    )
    t_count = len(turns)
    short_trace = t_count < 2

    evidence_bank_ids = set(
        (trace.get("case_context") or {}).get("evidence_bank_ids") or []
    )
    gold_goals = set((trace.get("case_context") or {}).get("gold_goals") or [])
    achieved_goals: Set[str] = set()
    for turn in turns:
        achieved_goals.update(str(goal) for goal in (turn.get("achieved_goals") or []))

    belief_concepts_union: Set[str] = set()
    belief_evidence_union: Set[str] = set()
    belief_total = 0
    desire_concepts_union: Set[str] = set()
    desire_type_counter: Counter = Counter()
    intention_labels: List[str] = []
    speakers: List[str] = []

    cumulative_u: Set[str] = set()
    unresolved_by_turn: List[Set[str]] = []
    desire_sets_by_turn: List[Set[str]] = []

    beliefs_by_agent: Dict[str, Set[str]] = defaultdict(set)

    for turn in turns:
        speaker = str(turn.get("sender_id") or "Unknown")
        speakers.append(speaker)

        b_concepts, b_evidence = _supported_belief_sets(turn)
        belief_concepts_union.update(b_concepts)
        belief_evidence_union.update(b_evidence)
        belief_total += len(b_concepts)
        beliefs_by_agent[speaker].update(b_concepts)

        d_concepts, d_types = _desire_sets(turn)
        desire_sets_by_turn.append(d_concepts)
        desire_concepts_union.update(d_concepts)
        desire_type_counter.update(d_types)

        label = (
            str(
                ((turn.get("bdi_state") or {}).get("intention_label") or "other")
            ).strip()
            or "other"
        )
        intention_labels.append(label)

        unresolved_by_turn.append(_unresolved_set(turn))

        cumulative_u.update(b_concepts)

    # --- 1) Belief metrics ---
    ec = _safe_div(len(belief_evidence_union), len(evidence_bank_ids))
    bv = _safe_div(belief_total, t_count)
    br = (
        0.0
        if belief_total == 0
        else 1.0 - _safe_div(len(belief_concepts_union), belief_total)
    )

    # --- 2) Desire metrics ---
    dc = float(len(desire_concepts_union))
    if short_trace:
        dcr = 0.0
        ds = 0.0
    else:
        deltas = []
        stabilities = []
        for i in range(1, t_count):
            j = _jaccard(desire_sets_by_turn[i], desire_sets_by_turn[i - 1])
            stabilities.append(j)
            deltas.append(1.0 - j)
        dcr = _safe_div(sum(deltas), len(deltas))
        ds = _safe_div(sum(stabilities), len(stabilities))

    dd = _normalized_entropy_from_counts(desire_type_counter)
    gc = _safe_div(len(achieved_goals & gold_goals), len(gold_goals))

    # --- 3) Intention metrics ---
    if short_trace:
        it = 0.0
    else:
        switches = 0
        for i in range(1, t_count):
            if intention_labels[i] != intention_labels[i - 1]:
                switches += 1
        it = _safe_div(switches, t_count - 1)

    seg_count = _segment_count(intention_labels)
    ip = _safe_div(t_count, seg_count)

    fixed_labels = list(INTENTION_LABELS) + ["other"]
    id_dist = _intention_distribution(intention_labels, fixed_labels)
    counter_for_entropy = Counter({k: v for k, v in id_dist.items() if v > 0})
    if len(counter_for_entropy) <= 1:
        id_h = 0.0
    else:
        entropy = 0.0
        for p in counter_for_entropy.values():
            entropy -= p * math.log(p)
        id_h = _safe_div(entropy, math.log(len(fixed_labels)))

    # PSE: 只要“belief 累积增长”或“未解决分歧减少”之一成立，记推进步 q_t=1
    if short_trace:
        pse = 0.0
    else:
        cumulative = set()
        q_vals = []
        for i in range(t_count):
            b_concepts, _ = _supported_belief_sets(turns[i])
            prev_cum = set(cumulative)
            cumulative.update(b_concepts)
            if i == 0:
                continue
            unresolved_prev = unresolved_by_turn[i - 1]
            unresolved_curr = unresolved_by_turn[i]
            progressed = (len(cumulative) - len(prev_cum)) > 0
            resolved_conflict = (len(unresolved_prev) - len(unresolved_curr)) > 0
            q_vals.append(1.0 if (progressed or resolved_conflict) else 0.0)
        pse = _safe_div(sum(q_vals), len(q_vals))

    # --- 4) Collaboration metrics ---
    if short_trace:
        hc = 0.0
        napp = 0.0
    else:
        hc_count = 0
        for i in range(1, t_count):
            if speakers[i] != speakers[i - 1]:
                hc_count += 1
        hc = float(hc_count)

        unique_agents = list(dict.fromkeys(speakers))
        n_agents = len(unique_agents)
        if n_agents <= 1:
            napp = 0.0
        else:
            transitions = Counter()
            out_count = Counter()
            for i in range(1, t_count):
                src = speakers[i - 1]
                dst = speakers[i]
                transitions[(src, dst)] += 1
                out_count[src] += 1
            total_trans = sum(transitions.values())
            if total_trans == 0:
                napp = 0.0
            else:
                entropy_weighted = 0.0
                for src in unique_agents:
                    src_out = out_count.get(src, 0)
                    if src_out <= 0:
                        continue
                    pi_i = src_out / float(total_trans)
                    local_entropy = 0.0
                    for dst in unique_agents:
                        cnt = transitions.get((src, dst), 0)
                        if cnt <= 0:
                            continue
                        p_ij = cnt / float(src_out)
                        local_entropy -= p_ij * math.log(p_ij)
                    entropy_weighted += pi_i * local_entropy
                napp = _safe_div(entropy_weighted, math.log(n_agents))

    # PB: 发言占比归一化熵
    speaker_counter = Counter(speakers)
    pb = _normalized_entropy_from_counts(speaker_counter)

    active_agents = list(speaker_counter.keys())
    n_active = len(active_agents)
    if n_active <= 1:
        sbo = 0.0
    else:
        pair_scores = []
        for i in range(n_active):
            for j in range(i + 1, n_active):
                a = active_agents[i]
                b = active_agents[j]
                pair_scores.append(_jaccard(beliefs_by_agent[a], beliefs_by_agent[b]))
        sbo = _safe_div(sum(pair_scores), len(pair_scores))

    # 统一输出 16 指标
    metrics = {
        "EC": ec,
        "BV": bv,
        "BR": br,
        "DC": dc,
        "DCR": dcr,
        "DS": ds,
        "DD": dd,
        "GC": gc,
        "IT": it,
        "IP": ip,
        "ID_H": id_h,
        "PSE": pse,
        "HC": hc,
        "PB": pb,
        "NAPP": napp,
        "SBO": sbo,
    }

    flags = dict(
        trace.get("data_presence_flags") or trace.get("computability_flags") or {}
    )

    result = {
        "trace_id": str(trace.get("trace_id") or ""),
        "run_id": str(trace.get("run_id") or ""),
        "case_id": str(trace.get("case_id") or ""),
        "stage": str(trace.get("stage") or ""),
        "model": str(trace.get("model") or ""),
        "architecture": str(trace.get("architecture") or ""),
        "short_trace": short_trace,
        "turn_count": t_count,
        "agent_count": len(active_agents),
        "metrics": {k: round(float(v), 6) for k, v in metrics.items()},
        "intention_distribution": {k: round(float(v), 6) for k, v in id_dist.items()},
        "data_presence_flags": flags,
    }
    return result


def _aggregate_numeric(case_rows: Sequence[Dict]) -> Dict:
    """对 case-level 指标做 mean/std/min/max 汇总。"""
    summary: Dict[str, Dict[str, float]] = {}
    for key in METRIC_KEYS:
        values = [float(row.get("metrics", {}).get(key, 0.0)) for row in case_rows]
        summary[key] = {
            "mean": round(mean(values), 6) if values else 0.0,
            "std": round(pstdev(values), 6) if len(values) > 1 else 0.0,
            "min": round(min(values), 6) if values else 0.0,
            "max": round(max(values), 6) if values else 0.0,
        }
    return summary


def _group_key(row: Dict) -> str:
    """分层统计键：architecture|stage|model。"""
    return "{}|{}|{}".format(
        row.get("architecture"), row.get("stage"), row.get("model")
    )


def evaluate_agent_traces(
    agent_traces_path: str, case_output_path: str, summary_output_path: str
) -> Dict:
    """指标评测主入口：读取 trace，写 case-level 与 summary。"""
    traces = list(iter_jsonl(agent_traces_path))
    case_rows = [_compute_case_metrics(trace) for trace in traces]
    write_jsonl(case_output_path, case_rows)

    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for row in case_rows:
        grouped[_group_key(row)].append(row)

    summary = {
        "input": {
            "agent_traces_path": agent_traces_path,
            "case_output_path": case_output_path,
        },
        "totals": {
            "cases": len(case_rows),
            "short_trace_cases": sum(1 for r in case_rows if r.get("short_trace")),
            "avg_turns_per_case": round(
                mean([r.get("turn_count", 0) for r in case_rows]), 6
            )
            if case_rows
            else 0.0,
        },
        "metrics_overall": _aggregate_numeric(case_rows),
        "metrics_by_group": {
            key: {
                "cases": len(rows),
                "metrics": _aggregate_numeric(rows),
            }
            for key, rows in grouped.items()
        },
        "metrics_per_case": [
            {
                "case_id": row.get("case_id"),
                "trace_id": row.get("trace_id"),
                "run_id": row.get("run_id"),
                "stage": row.get("stage"),
                "model": row.get("model"),
                "architecture": row.get("architecture"),
                "turn_count": row.get("turn_count"),
                "agent_count": row.get("agent_count"),
                "metrics": row.get("metrics"),
            }
            for row in case_rows
        ],
    }
    write_json(summary_output_path, summary)
    return summary
