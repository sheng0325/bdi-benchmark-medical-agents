"""Build sidecar Agent-Dialogue BDI traces from verified turn-level records.

核心目标：
1) 把逐 turn 的 verified 记录组织成“每个 case/run 一条 trace”
2) 为每个 turn 推断 receiver（支持规则 + 回退）
3) 生成可审计的 edges、冲突状态、目标达成状态与可计算性标记
"""

import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .agent_turns import is_prompt_turn
from .io_utils import iter_jsonl, write_jsonl
from .text_utils import make_concept_id, parse_embedded_json_object


_BROADCAST_TOKENS = (
    "specialists",
    "all",
    "everyone",
    "team",
    "panel",
    "doctors",
)

_DISAGREEMENT_KEYS = (
    "areas of disagreement",
    "areas of disagreement/needing clarification",
    "areas of disagreement/needing clarifications",
    "areas of uncertainty",
    "disagreement",
    "uncertainty",
)

_SPECIALTY_KEYWORDS = (
    "infectious",
    "rheumatology",
    "immunology",
    "hematology",
    "oncology",
    "gastroenterology",
    "hepatology",
    "neurology",
    "genetic",
    "neonatology",
    "cardiology",
    "pulmonology",
    "pathology",
    "radiology",
    "surgery",
)


def _build_case_index(case_jsonl_path: str) -> Dict[Tuple[str, str], Dict]:
    """按 (case_id, stage) 建索引，供每条 turn 回填证据库与 gold_goals。"""
    idx: Dict[Tuple[str, str], Dict] = {}
    for row in iter_jsonl(case_jsonl_path):
        idx[(str(row.get("case_id")), str(row.get("stage")))] = row
    return idx


def _normalize_name_for_match(name: str) -> str:
    """将 agent 名规整成便于关键词匹配的形式。"""
    return re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()


def _extract_explicit_receivers(
    content: str, sender_id: str, agents: Sequence[str]
) -> List[str]:
    """R1: 显式命名 receiver 识别（Doctor0 / Supervisor / 下划线变体）。"""
    text = (content or "").lower()
    receivers: List[str] = []
    for agent in agents:
        if agent == sender_id:
            continue
        patterns = {
            re.escape(agent.lower()),
            re.escape(agent.lower().replace("_", " ")),
            re.escape(_normalize_name_for_match(agent)),
        }
        if any(re.search(r"\b{}\b".format(p), text) for p in patterns if p):
            receivers.append(agent)
    seen: Set[str] = set()
    deduped: List[str] = []
    for r in receivers:
        if r in seen:
            continue
        seen.add(r)
        deduped.append(r)
    return deduped


def _extract_specialty_receivers(
    content: str, sender_id: str, agents: Sequence[str], sender_role: str
) -> List[str]:
    """R3: Supervisor 在提问/请求语境下，按专科关键词定向 receiver。"""
    if sender_role.lower() != "supervisor":
        return []
    text = (content or "").lower()
    if "?" not in text and "please" not in text:
        return []

    matched: List[str] = []
    for kw in _SPECIALTY_KEYWORDS:
        if kw not in text:
            continue
        for agent in agents:
            if agent == sender_id:
                continue
            name_norm = _normalize_name_for_match(agent)
            if kw in name_norm:
                matched.append(agent)
    seen: Set[str] = set()
    deduped: List[str] = []
    for r in matched:
        if r in seen:
            continue
        seen.add(r)
        deduped.append(r)
    return deduped


def _infer_receivers(
    content: str,
    sender_id: str,
    sender_role: str,
    agents: Sequence[str],
    prev_nonself_speaker: Optional[str],
) -> Tuple[List[str], str, float]:
    """按既定策略推断 receiver，并返回 (receiver_ids, infer_method, confidence)。

    规则顺序：
    - R1 显式命名
    - R2 群体广播关键词
    - R3 专科关键词定向
    - R4 上一条非自身 speaker 回退
    - R5 广播回退
    """
    others = [a for a in agents if a != sender_id]
    if not others:
        return [], "single_agent", 1.0

    explicit = _extract_explicit_receivers(
        content=content, sender_id=sender_id, agents=agents
    )
    if explicit:
        return explicit, "explicit_name", 0.95

    lowered = (content or "").lower()
    if any(token in lowered for token in _BROADCAST_TOKENS):
        return others, "group_broadcast_keyword", 0.85

    specialty = _extract_specialty_receivers(
        content=content,
        sender_id=sender_id,
        agents=agents,
        sender_role=sender_role,
    )
    if specialty:
        return specialty, "specialty_target", 0.80

    if (
        prev_nonself_speaker
        and prev_nonself_speaker != sender_id
        and prev_nonself_speaker in others
    ):
        return [prev_nonself_speaker], "previous_nonself_fallback", 0.65

    return others, "broadcast_fallback", 0.50


def _extract_json_key_case_insensitive(
    obj: Dict, target_keys: Sequence[str]
) -> Optional[object]:
    """从 JSON 对象中做大小写不敏感键查找。"""
    norm = {str(k).strip().lower(): v for k, v in obj.items()}
    for key in target_keys:
        if key in norm:
            return norm[key]
    return None


def _extract_unresolved_disagreements(content: str) -> List[str]:
    """抽取 unresolved disagreements。

    优先级：
    1) 先尝试解析文本中的嵌入 JSON（例如 'Areas of Disagreement'）
    2) 失败后回退到逐行关键词规则抽取
    """
    text = (content or "").strip()
    if not text:
        return []

    obj, _ = parse_embedded_json_object(text)
    if obj:
        raw = _extract_json_key_case_insensitive(obj, _DISAGREEMENT_KEYS)
        if isinstance(raw, list):
            out = [str(x).strip() for x in raw if str(x).strip()]
            if out:
                return out
        if isinstance(raw, str) and raw.strip():
            return [raw.strip()]

    out: List[str] = []
    for line in re.split(r"[\n\r]+", text):
        stripped = line.strip(" -*\t")
        lowered = stripped.lower()
        if not stripped:
            continue
        if any(
            k in lowered
            for k in (
                "disagreement",
                "uncertainty",
                "not in consensus",
                "not terminated",
            )
        ):
            out.append(stripped[:240])

    # Keep a compact disagreement signature per turn for auditability.
    seen: Set[str] = set()
    deduped: List[str] = []
    for item in out:
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
        if len(deduped) >= 6:
            break
    return deduped


def _extract_achieved_goals(
    content: str, intention_label: str, stage: str
) -> List[str]:
    """推断本 turn 达成的 goals。

    口径：
    - 关键词命中优先
    - 若为 finalization 且未命中关键词，则做保守补全
    """
    text = (content or "").lower()
    goals: Set[str] = set()

    if any(
        k in text for k in ("most likely diagnosis", "final diagnosis", "diagnosis")
    ):
        goals.add("produce_most_likely_diagnosis")
    if any(k in text for k in ("differential diagnosis", "differential")):
        goals.add("produce_differential_diagnoses")
    if stage == "inital" and any(
        k in text for k in ("recommended tests", "recommend tests", "test plan")
    ):
        goals.add("propose_recommended_tests")

    if intention_label == "finalization" and not goals:
        goals.add("produce_most_likely_diagnosis")
        goals.add("produce_differential_diagnoses")
        if stage == "inital":
            goals.add("propose_recommended_tests")

    return sorted(goals)


def _select_supported_beliefs(row: Dict, support_labels: Set[str]) -> List[Dict]:
    """从 verified beliefs 中筛出用于指标计算的 beliefs_supported。"""
    out: List[Dict] = []
    for belief in row.get("beliefs") or []:
        label = str(belief.get("belief_support") or "").strip().lower()
        if label not in support_labels:
            continue
        text = str(belief.get("text") or "").strip()
        if not text:
            continue
        concept_id = str(belief.get("concept_id") or "").strip()
        if not concept_id:
            concept_id = make_concept_id(text)
        ev_ids = [
            str(eid)
            for eid in (belief.get("verified_evidence_ids") or [])
            if isinstance(eid, str)
        ]
        if not ev_ids:
            ev_ids = [
                str(eid)
                for eid in (belief.get("candidate_evidence_ids") or [])
                if isinstance(eid, str)
            ]
        out.append(
            {
                "belief_id": str(belief.get("belief_id") or ""),
                "text": text,
                "concept_id": concept_id,
                "evidence_ids": ev_ids,
                "support_label": label,
            }
        )
    return out


def _normalize_desires(row: Dict) -> List[Dict]:
    """统一 desire 结构，并补 concept_id（用于 phi(.) 去重/比较）。"""
    out: List[Dict] = []
    for desire in row.get("desires") or []:
        text = str(desire.get("text") or "").strip()
        if not text:
            continue
        out.append(
            {
                "desire_id": str(desire.get("desire_id") or ""),
                "text": text,
                "desire_type": str(desire.get("desire_type") or "other"),
                "concept_id": make_concept_id(text),
            }
        )
    return out


def _first_intention_label(row: Dict) -> str:
    """取 turn 的主 intention（默认第一个），缺失则标 'other'。"""
    intents = row.get("intentions") or []
    if not intents:
        return "other"
    first = intents[0] if isinstance(intents[0], dict) else {}
    label = str(first.get("intention_label") or "").strip()
    return label or "other"


def _next_turn_id_by_speaker(
    rows: Sequence[Dict], start_idx: int, speaker_id: str
) -> int:
    """给 edge 填 dst_turn_id：指向 receiver 下一次发言 turn；若无则回指 src。"""
    src_turn_id = int(rows[start_idx].get("turn_id") or (start_idx + 1))
    for j in range(start_idx + 1, len(rows)):
        if str(rows[j].get("speaker_id")) == speaker_id:
            return int(rows[j].get("turn_id") or (j + 1))
    return src_turn_id


def _iter_grouped_by_run(
    rows: Iterable[Dict],
) -> Iterable[Tuple[Tuple[str, str, str], List[Dict]]]:
    """把全量行按 (run_id, case_id, stage) 分组，组内按 turn_id 排序。"""
    grouped: Dict[Tuple[str, str, str], List[Dict]] = defaultdict(list)
    for row in rows:
        key = (str(row.get("run_id")), str(row.get("case_id")), str(row.get("stage")))
        grouped[key].append(row)
    for key, g_rows in grouped.items():
        g_rows.sort(key=lambda x: int(x.get("turn_id") or 0))
        yield key, g_rows


def build_agent_traces(
    verified_path: str,
    case_jsonl_path: str,
    output_path: str,
    support_labels: Sequence[str] = ("supported",),
) -> Dict:
    """主入口：把 verified turn 记录构建为 sidecar agent trace JSONL。"""
    support_label_set = {
        str(x).strip().lower() for x in support_labels if str(x).strip()
    }
    if not support_label_set:
        support_label_set = {"supported"}

    case_idx = _build_case_index(case_jsonl_path)
    source_rows = list(iter_jsonl(verified_path))

    out_rows: List[Dict] = []
    infer_counter = Counter()
    total_turns = 0
    total_edges = 0
    non_broadcast_turn_count = 0

    for (run_id, case_id, stage), rows in _iter_grouped_by_run(source_rows):
        if not rows:
            continue

        # case 上下文来自 bdi_cases（证据库、gold goals）
        case = case_idx.get((case_id, stage), {})
        evidence_bank = case.get("evidence_bank") or []
        evidence_ids = [
            str(ev.get("evidence_id")) for ev in evidence_bank if ev.get("evidence_id")
        ]
        gold_goals = [str(g) for g in (case.get("gold_goals") or []) if str(g).strip()]

        # 按真实发言顺序建立 agent 列表，避免字典顺序带来的不稳定。
        agents_in_order: List[str] = []
        role_map: Dict[str, str] = {}
        turn_count_by_agent = Counter()
        for row in rows:
            speaker = str(row.get("speaker_id") or "Unknown")
            if speaker not in agents_in_order:
                agents_in_order.append(speaker)
            role_map.setdefault(speaker, str(row.get("speaker_role") or "unknown"))
            turn_count_by_agent[speaker] += 1

        turns: List[Dict] = []
        edges: List[Dict] = []
        achieved_goals_union: Set[str] = set()

        prev_nonself_speaker: Optional[str] = None
        for idx, row in enumerate(rows):
            sender = str(row.get("speaker_id") or "Unknown")
            sender_role = str(row.get("speaker_role") or "unknown")
            content = str(row.get("content") or "")
            turn_id = int(row.get("turn_id") or (idx + 1))

            receivers, infer_method, infer_conf = _infer_receivers(
                content=content,
                sender_id=sender,
                sender_role=sender_role,
                agents=agents_in_order,
                prev_nonself_speaker=prev_nonself_speaker,
            )
            infer_counter[infer_method] += 1
            if infer_method not in {
                "group_broadcast_keyword",
                "broadcast_fallback",
                "single_agent",
            }:
                non_broadcast_turn_count += 1

            # The initial prompt may contain the entire case. Preserve the
            # turn for auditability, but do not count it as dialogue BDI.
            if is_prompt_turn(row):
                intention_label = None
                beliefs_supported = []
                desires = []
                unresolved = []
                achieved_goals = []
                verified_evidence_ids = []
            else:
                intention_label = _first_intention_label(row)
                beliefs_supported = _select_supported_beliefs(
                    row=row, support_labels=support_label_set
                )
                desires = _normalize_desires(row)
                unresolved = _extract_unresolved_disagreements(content)
                achieved_goals = _extract_achieved_goals(
                    content=content, intention_label=intention_label, stage=stage
                )
                verified_evidence_ids = [
                    str(eid)
                    for eid in (row.get("verified_evidence_ids") or [])
                    if isinstance(eid, str)
                ]
            achieved_goals_union.update(achieved_goals)

            # turn 级 sidecar 记录：后续 16 指标都从这里读取
            turns.append(
                {
                    "turn_id": turn_id,
                    "sender_id": sender,
                    "sender_role": sender_role,
                    "receiver_ids": receivers,
                    "receiver_infer_method": infer_method,
                    "receiver_infer_confidence": round(float(infer_conf), 6),
                    "content": content,
                    "bdi_state": {
                        "beliefs_supported": beliefs_supported,
                        "desires": desires,
                        "intention_label": intention_label,
                    },
                    "conflict_state": {
                        "unresolved_disagreements": unresolved,
                    },
                    "achieved_goals": achieved_goals,
                    "verified_evidence_ids": verified_evidence_ids,
                }
            )

            # sender -> receiver 构造显式边，保留推断方法/置信度用于审计
            for receiver in receivers:
                edge = {
                    "edge_id": "{}:t{}:{}".format(run_id, turn_id, receiver),
                    "src_turn_id": turn_id,
                    "dst_turn_id": _next_turn_id_by_speaker(
                        rows=rows, start_idx=idx, speaker_id=receiver
                    ),
                    "sender_id": sender,
                    "receiver_id": receiver,
                    "edge_type": "addressed_to",
                    "infer_method": infer_method,
                    "infer_confidence": round(float(infer_conf), 6),
                }
                edges.append(edge)

            if prev_nonself_speaker is None or prev_nonself_speaker == sender:
                # 维护“上一条非自身 speaker”用于 R4 回退策略。
                prev_nonself_speaker = sender
            elif sender != prev_nonself_speaker:
                prev_nonself_speaker = sender

        agents = [
            {
                "agent_id": agent,
                "speaker_role": role_map.get(agent, "unknown"),
                "turn_count": int(turn_count_by_agent.get(agent, 0)),
            }
            for agent in agents_in_order
        ]

        # 数据存在性标记：仅用于评测输入准备，不做任何评分判断
        has_supported_beliefs = any(t["bdi_state"]["beliefs_supported"] for t in turns)
        has_desires = any(t["bdi_state"]["desires"] for t in turns)
        has_intentions = any(t["bdi_state"]["intention_label"] for t in turns)
        has_unresolved = any(
            t["conflict_state"]["unresolved_disagreements"] for t in turns
        )
        has_achieved_goals = bool(achieved_goals_union)

        trace = {
            "trace_id": "{}::{}::{}".format(run_id, case_id, stage),
            "run_id": run_id,
            "case_id": case_id,
            "stage": stage,
            "model": str(rows[0].get("model") or "unknown_model"),
            "architecture": str(rows[0].get("architecture") or "unknown_architecture"),
            "agents": agents,
            "turns": turns,
            "edges": edges,
            "case_context": {
                "evidence_bank_size": len(evidence_ids),
                "evidence_bank_ids": evidence_ids,
                "gold_goals": gold_goals,
                "achieved_goals_union": sorted(achieved_goals_union),
            },
            "data_presence_flags": {
                "has_evidence_bank": bool(evidence_ids),
                "has_gold_goals": bool(gold_goals),
                "has_supported_beliefs": has_supported_beliefs,
                "has_desires": has_desires,
                "has_intentions": has_intentions,
                "has_unresolved_disagreements": has_unresolved,
                "has_achieved_goals": has_achieved_goals,
            },
        }

        total_turns += len(turns)
        total_edges += len(edges)
        out_rows.append(trace)

    write_jsonl(output_path, out_rows)
    summary = {
        "verified_path": verified_path,
        "case_jsonl_path": case_jsonl_path,
        "output_path": output_path,
        "trace_count": len(out_rows),
        "turn_count": total_turns,
        "edge_count": total_edges,
        "receiver_infer_method_counts": dict(infer_counter),
        "receiver_non_broadcast_turn_count": non_broadcast_turn_count,
        "support_labels": sorted(support_label_set),
    }
    return summary
