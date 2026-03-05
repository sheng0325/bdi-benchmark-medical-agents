"""Text parsing, sentence splitting, and lexical matching utilities."""

import hashlib
import json
import re
from typing import Dict, List, Optional, Sequence, Tuple


_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_UNIT_RE = re.compile(r"(mmhg|mg/dl|cm|mm|kg|g/l|years?|year-old|%)", re.IGNORECASE)

_SECTION_PRIOR = {
    "Initial Test Results": 1.0,
    "Clinical Presentation": 0.9,
    "Physical Examination": 0.75,
    "Further Diagnostic Tests": 0.75,
    "Past Medical History": 0.65,
    "Basic Information": 0.55,
}


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def sentence_split_with_spans(text: str) -> List[Tuple[str, int, int]]:
    """Split a paragraph into sentence-like spans with char offsets."""
    out: List[Tuple[str, int, int]] = []
    if not text:
        return out
    for m in re.finditer(r"[^.!?]+[.!?]?", text):
        chunk = m.group(0)
        if not chunk or not chunk.strip():
            continue
        leading = len(chunk) - len(chunk.lstrip())
        trailing = len(chunk) - len(chunk.rstrip())
        start = m.start() + leading
        end = m.end() - trailing
        sent = text[start:end].strip()
        if sent:
            out.append((normalize_ws(sent), start, end))
    return out


def _extract_first_balanced_object(text: str) -> Optional[str]:
    in_string = False
    escaped = False
    depth = 0
    start = -1
    for idx, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            if depth == 0:
                start = idx
            depth += 1
            continue
        if ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start != -1:
                return text[start : idx + 1]
    return None


def _escape_control_chars_in_json_string(text: str) -> str:
    out: List[str] = []
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                out.append(ch)
                escaped = False
                continue
            if ch == "\\":
                out.append(ch)
                escaped = True
                continue
            if ch == '"':
                out.append(ch)
                in_string = False
                continue
            if ch == "\n":
                out.append("\\n")
                continue
            if ch == "\r":
                out.append("\\r")
                continue
            if ch == "\t":
                out.append("\\t")
                continue
            out.append(ch)
        else:
            out.append(ch)
            if ch == '"':
                in_string = True
                escaped = False
    return "".join(out)


def split_long_sentence_with_spans(
    sentence: str,
    start: int,
    end: int,
    max_chars: int = 220,
) -> List[Tuple[str, int, int]]:
    text = normalize_ws(sentence)
    if not text:
        return []
    if len(text) <= max_chars:
        return [(text, start, end)]

    parts: List[str] = []
    cursor = 0
    n = len(text)
    while cursor < n:
        remaining = n - cursor
        if remaining <= max_chars:
            chunk = text[cursor:].strip()
            if chunk:
                parts.append(chunk)
            break

        window = text[cursor : cursor + max_chars + 1]
        split_at = -1
        for sep in ["; ", ": ", ", "]:
            pos = window.rfind(sep)
            if pos > split_at:
                split_at = pos + 1
        if split_at < int(max_chars * 0.6):
            split_at = window.rfind(" ")
        if split_at <= 0:
            split_at = max_chars

        chunk = text[cursor : cursor + split_at].strip()
        if chunk:
            parts.append(chunk)
        cursor += split_at
        while cursor < n and text[cursor] == " ":
            cursor += 1

    if len(parts) <= 1:
        return [(text, start, end)]

    span_len = max(1, end - start)
    total_part_chars = sum(len(p) for p in parts)
    out: List[Tuple[str, int, int]] = []
    prev_offset = 0
    for idx, part in enumerate(parts):
        next_offset = prev_offset + len(part)
        part_start = start + int(round((prev_offset / total_part_chars) * span_len))
        if idx == len(parts) - 1:
            part_end = end
        else:
            part_end = start + int(round((next_offset / total_part_chars) * span_len))
        if part_end <= part_start:
            part_end = min(end, part_start + 1)
        out.append((part, part_start, part_end))
        prev_offset = next_offset
    return out


def parse_embedded_json_object(payload: str) -> Tuple[Optional[Dict], Optional[str]]:
    """Best-effort parser for JSON serialized multiple times as string."""
    if payload is None:
        return None, "payload_is_none"

    raw = payload.strip()
    if not raw:
        return None, "payload_is_empty"

    def _try(candidate: str) -> Optional[Dict]:
        try:
            loaded = json.loads(candidate)
            if isinstance(loaded, dict):
                return loaded
        except Exception:
            return None
        return None

    candidates = [raw, raw.replace("```json", "").replace("```", "").strip()]
    if raw.startswith("```"):
        candidates.append(raw.strip("`"))
    if raw.startswith('"') and raw.endswith('"'):
        candidates.append(raw[1:-1])

    seen = set()
    queue = list(candidates)
    for _ in range(4):
        new_items: List[str] = []
        for cand in list(queue):
            cand = cand.strip()
            if not cand or cand in seen:
                continue
            seen.add(cand)
            obj = _try(cand)
            if obj is not None:
                return obj, None
            try:
                loaded = json.loads(cand)
            except Exception:
                continue
            if isinstance(loaded, str):
                loaded_text = loaded.strip()
                if loaded_text and loaded_text not in seen:
                    new_items.append(loaded_text)
        queue.extend(new_items)

    for cand in queue:
        block = _extract_first_balanced_object(cand)
        if not block:
            continue
        obj = _try(block)
        if obj is not None:
            return obj, None
        repaired = _escape_control_chars_in_json_string(block)
        obj = _try(repaired)
        if obj is not None:
            return obj, None

    for cand in candidates:
        obj = _try(cand)
        if obj is not None:
            return obj, None

    return None, "unable_to_parse_embedded_json"


def lexical_overlap_score(a: str, b: str) -> float:
    """Hybrid lexical score in [0,1], robust to short/long sentence mismatch."""
    ta = set(tokenize(a))
    tb = set(tokenize(b))
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    jaccard = inter / float(len(ta | tb))
    containment = inter / float(min(len(ta), len(tb)))
    return max(jaccard, containment)


def section_prior_score(section: Optional[str]) -> float:
    if not section:
        return 0.55
    return float(_SECTION_PRIOR.get(str(section), 0.55))


def numeric_unit_bonus(a: str, b: str) -> float:
    a_text = (a or "").lower()
    b_text = (b or "").lower()

    has_num_a = bool(_NUM_RE.search(a_text))
    has_num_b = bool(_NUM_RE.search(b_text))
    has_unit_a = bool(_UNIT_RE.search(a_text))
    has_unit_b = bool(_UNIT_RE.search(b_text))

    score = 0.0
    if has_num_a and has_num_b:
        score += 0.5
    if has_unit_a and has_unit_b:
        score += 0.5
    return min(1.0, score)


def hybrid_overlap_score(text: str, evidence_text: str, section: Optional[str]) -> float:
    lexical = lexical_overlap_score(text, evidence_text)
    if lexical <= 0.0:
        return 0.0
    prior = section_prior_score(section)
    num_bonus = numeric_unit_bonus(text, evidence_text)
    score = 0.70 * lexical + 0.20 * prior + 0.10 * num_bonus
    return max(0.0, min(1.0, score))


def max_lexical_overlap(text: str, candidates: Sequence[str]) -> float:
    """Return max lexical overlap against candidate texts."""
    best = 0.0
    for cand in candidates:
        score = lexical_overlap_score(text, cand or "")
        if score > best:
            best = score
    return best


def make_concept_id(text: str) -> str:
    toks = tokenize(text)[:8]
    prefix = "_".join(toks) if toks else "empty"
    prefix = prefix[:48]
    digest = hashlib.md5((text or "").encode("utf-8")).hexdigest()[:8]
    return "c:{}:{}".format(prefix, digest)
