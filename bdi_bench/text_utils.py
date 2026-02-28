"""Text parsing, sentence splitting, and lexical matching utilities."""

import hashlib
import json
import re
from typing import Dict, List, Optional, Sequence, Tuple


_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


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
            if isinstance(loaded, str):
                loaded_2 = json.loads(loaded)
                if isinstance(loaded_2, dict):
                    return loaded_2
        except Exception:
            return None
        return None

    candidates = [raw]
    if raw.startswith("```"):
        candidates.append(raw.strip("`"))
        candidates.append(raw.replace("```json", "").replace("```", "").strip())
    if raw.startswith('"') and raw.endswith('"'):
        candidates.append(raw[1:-1])

    for cand in candidates:
        obj = _try(cand)
        if obj is not None:
            return obj, None

    # fallback: extract first json object block
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        cand = match.group(0)
        obj = _try(cand)
        if obj is not None:
            return obj, None
        try:
            obj_2 = json.loads(cand)
            if isinstance(obj_2, dict):
                return obj_2, None
        except Exception:
            pass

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
