"""Utilities for separating benchmark prompt turns from agent dialogue turns."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List


def is_prompt_turn(row_or_turn: Dict[str, Any]) -> bool:
    """Return True for the first benchmark prompt, not later dialogue turns."""
    try:
        turn_id = int(row_or_turn.get("turn_id"))
    except (TypeError, ValueError):
        return False
    return turn_id == 1


def agent_dialogue_turns(turns: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only turns that should count as agent dialogue for BDI scoring."""
    return [turn for turn in turns if not is_prompt_turn(turn)]
