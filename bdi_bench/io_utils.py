"""I/O helpers for JSON and JSONL files."""

import json
import os
from typing import Dict, Iterable, Iterator, List, Optional


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
            os.makedirs(parent, exist_ok=True)


def resolve_output_path(path: str, avoid_overwrite: bool = True, width: int = 3) -> str:
    """Return a non-conflicting path by appending _001, _002... before extension."""
    if not avoid_overwrite:
        return path
    if not os.path.exists(path):
        return path

    base, ext = os.path.splitext(path)
    idx = 1
    while True:
        candidate = "{}_{}{}".format(base, str(idx).zfill(width), ext)
        if not os.path.exists(candidate):
            return candidate
        idx += 1


def read_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj: Dict) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def iter_jsonl(path: str) -> Iterator[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: str, rows: Iterable[Dict]) -> int:
    ensure_parent_dir(path)
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def append_jsonl(path: str, row: Dict) -> None:
    ensure_parent_dir(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def maybe_write_json(path: Optional[str], obj: Dict) -> None:
    if path:
        write_json(path, obj)
