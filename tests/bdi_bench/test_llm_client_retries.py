import urllib.error

from bdi_bench import llm_client
from bdi_bench.llm_client import LLMConfig, generate_json


def test_generate_json_cools_down_between_failed_retry_attempts(monkeypatch, capsys):
    calls = []
    sleeps = []

    def fake_chat_completion(cfg, system_prompt, user_prompt):
        calls.append(user_prompt)
        if len(calls) == 1:
            raise urllib.error.URLError("temporary")
        return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    monkeypatch.setattr(llm_client, "_chat_completion", fake_chat_completion)
    monkeypatch.setattr(llm_client.time, "sleep", lambda seconds: sleeps.append(seconds))

    result, meta = generate_json(
        prompt="prompt",
        schema_name="schema",
        model_cfg=LLMConfig(
            provider="compatible",
            model="demo",
            base_url="https://example.com",
            api_key="k",
            max_retries=2,
            retry_cooldown_initial_sec=7,
            retry_cooldown_max_sec=30,
        ),
        system_prompt="system",
    )

    captured = capsys.readouterr()
    assert result == {"ok": True}
    assert meta["retry_count"] == 1
    assert sleeps == [7]
    assert "retry 1/2 after url_error; cooling down 7.0s" in captured.err


def test_generate_json_can_suppress_retry_stderr(monkeypatch, capsys):
    calls = []
    sleeps = []

    def fake_chat_completion(cfg, system_prompt, user_prompt):
        calls.append(user_prompt)
        if len(calls) == 1:
            raise urllib.error.URLError("temporary")
        return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    monkeypatch.setattr(llm_client, "_chat_completion", fake_chat_completion)
    monkeypatch.setattr(llm_client.time, "sleep", lambda seconds: sleeps.append(seconds))

    result, meta = generate_json(
        prompt="prompt",
        schema_name="schema",
        model_cfg=LLMConfig(
            provider="compatible",
            model="demo",
            base_url="https://example.com",
            api_key="k",
            max_retries=2,
            retry_cooldown_initial_sec=7,
            retry_cooldown_max_sec=30,
            log_retries=False,
        ),
        system_prompt="system",
    )

    captured = capsys.readouterr()
    assert result == {"ok": True}
    assert meta["retry_count"] == 1
    assert sleeps == [7]
    assert "[LLM retry]" not in captured.err


def test_generate_json_env_can_suppress_retry_stderr(monkeypatch, capsys):
    calls = []
    sleeps = []

    def fake_chat_completion(cfg, system_prompt, user_prompt):
        calls.append(user_prompt)
        if len(calls) == 1:
            raise urllib.error.URLError("temporary")
        return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    monkeypatch.setattr(llm_client, "_chat_completion", fake_chat_completion)
    monkeypatch.setattr(llm_client.time, "sleep", lambda seconds: sleeps.append(seconds))
    monkeypatch.setenv("BDI_LLM_LOG_RETRIES", "0")

    result, meta = generate_json(
        prompt="prompt",
        schema_name="schema",
        model_cfg=LLMConfig(
            provider="compatible",
            model="demo",
            base_url="https://example.com",
            api_key="k",
            max_retries=2,
            retry_cooldown_initial_sec=7,
            retry_cooldown_max_sec=30,
            log_retries=True,
        ),
        system_prompt="system",
    )

    captured = capsys.readouterr()
    assert result == {"ok": True}
    assert meta["retry_count"] == 1
    assert sleeps == [7]
    assert "[LLM retry]" not in captured.err
