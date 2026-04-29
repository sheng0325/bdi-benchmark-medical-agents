from bdi_bench.agent_turns import agent_dialogue_turns, is_prompt_turn


def test_prompt_turn_only_matches_initial_conversation_item():
    assert is_prompt_turn({"turn_id": 1, "sender_id": "user", "sender_role": "user"})
    assert is_prompt_turn({"turn_id": 1, "speaker_id": "Admin", "speaker_role": "admin"})
    assert is_prompt_turn({"turn_id": 1, "speaker_id": "Doctor0", "speaker_role": "doctor"})
    assert not is_prompt_turn({"turn_id": 2, "speaker_id": "Admin", "speaker_role": "admin"})
    assert not is_prompt_turn({"turn_id": 3, "sender_id": "user", "sender_role": "user"})


def test_agent_dialogue_turns_skips_only_first_turn():
    turns = [
        {"turn_id": 1, "sender_id": "Admin", "sender_role": "admin"},
        {"turn_id": 2, "sender_id": "Doctor0", "sender_role": "doctor"},
        {"turn_id": 3, "sender_id": "user", "sender_role": "user"},
    ]

    kept = agent_dialogue_turns(turns)

    assert [turn["turn_id"] for turn in kept] == [2, 3]
