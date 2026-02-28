"""LLM client utilities for OpenAI-compatible APIs (DeepSeek/Qwen/etc.)."""

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass
class LLMConfig:
    provider: str
    model: str
    base_url: str
    api_key_env: Optional[str] = None
    api_key: Optional[str] = None
    timeout: int = 120
    temperature: float = 0.0
    max_retries: int = 3
    max_output_tokens: int = 1500
    request_interval_sec: float = 0.0

    def resolved_api_key(self) -> Optional[str]:
        if self.api_key_env:
            env_value = os.environ.get(self.api_key_env)
            if env_value:
                return env_value
        if self.api_key:
            return self.api_key
        return None


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """
    Minimal YAML parser for flat key-value config.
    Supports:
      key: value
      key: "value"
      key: 'value'
      key: 123
      key: 1.23
      key: true/false
    """
    out: Dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip()
        val = v.strip()
        if not val:
            out[key] = ""
            continue
        if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
            out[key] = val[1:-1]
            continue
        lower = val.lower()
        if lower in {"true", "false"}:
            out[key] = lower == "true"
            continue
        if re.fullmatch(r"-?\d+", val):
            out[key] = int(val)
            continue
        if re.fullmatch(r"-?\d+\.\d+", val):
            out[key] = float(val)
            continue
        out[key] = val
    return out


def load_model_config(config_path: str) -> LLMConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        text = f.read()

    if config_path.endswith(".json"):
        data = json.loads(text)
    else:
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(text)
        except Exception:
            data = _parse_simple_yaml(text)

    return LLMConfig(
        provider=str(data.get("provider", "compatible")),
        model=str(data.get("model", "")),
        base_url=str(data.get("base_url", "")).rstrip("/"),
        api_key_env=data.get("api_key_env"),
        api_key=data.get("api_key"),
        timeout=int(data.get("timeout", 120)),
        temperature=float(data.get("temperature", 0.0)),
        max_retries=int(data.get("max_retries", 3)),
        max_output_tokens=int(data.get("max_output_tokens", 1500)),
        request_interval_sec=float(data.get("request_interval_sec", 0.0)),
    )


def _extract_json_text(raw: str) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Best-effort JSON parse; returns (obj, json_repair_applied)."""
    if raw is None:
        return None, False
    text = raw.strip()
    if not text:
        return None, False

    # Direct parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj, False
    except Exception:
        pass

    # Fenced block
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        candidate = fence.group(1)
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj, True
        except Exception:
            pass

    # First object-like substring
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj, True
        except Exception:
            pass

    return None, False


def _chat_completion(
    cfg: LLMConfig,
    system_prompt: str,
    user_prompt: str,
) -> Dict[str, Any]:
    api_key = cfg.resolved_api_key()
    if not api_key:
        raise RuntimeError(
            "No API key resolved. Set environment variable '{}' or provide api_key in config.".format(
                cfg.api_key_env or "YOUR_API_KEY_ENV"
            )
        )
    if not cfg.model or not cfg.base_url:
        raise RuntimeError("Model config missing required fields: model/base_url.")

    url = cfg.base_url + "/chat/completions"
    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": cfg.temperature,
        "response_format": {"type": "json_object"},
        "max_tokens": cfg.max_output_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url=url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer {}".format(api_key))

    with urllib.request.urlopen(req, timeout=cfg.timeout) as resp:
        body = resp.read().decode("utf-8")
    parsed = json.loads(body)
    return parsed


def generate_json(
    prompt: str,
    schema_name: str,
    model_cfg: LLMConfig,
    system_prompt: str,
    max_retries_override: Optional[int] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    retries = max_retries_override if max_retries_override is not None else model_cfg.max_retries
    last_error = None
    total_retry = 0
    json_repair_applied = False

    for attempt in range(retries + 1):
        total_retry = attempt
        try:
            if model_cfg.request_interval_sec > 0 and attempt > 0:
                time.sleep(model_cfg.request_interval_sec)
            resp = _chat_completion(model_cfg, system_prompt=system_prompt, user_prompt=prompt)
            content = (
                resp.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            obj, repaired = _extract_json_text(content)
            json_repair_applied = json_repair_applied or repaired
            if obj is None:
                last_error = "json_parse_failed"
                continue
            meta = {
                "ok": True,
                "schema_name": schema_name,
                "retry_count": attempt,
                "json_repair_applied": json_repair_applied,
                "error_type": None,
                "raw_content": content,
                "usage": resp.get("usage"),
            }
            return obj, meta
        except urllib.error.HTTPError as e:
            last_error = "http_error_{}".format(e.code)
        except urllib.error.URLError:
            last_error = "url_error"
        except TimeoutError:
            last_error = "timeout"
        except Exception as e:  # pragma: no cover - defensive
            last_error = "exception_{}".format(type(e).__name__)

    meta = {
        "ok": False,
        "schema_name": schema_name,
        "retry_count": total_retry,
        "json_repair_applied": json_repair_applied,
        "error_type": last_error,
        "raw_content": None,
        "usage": None,
    }
    return None, meta

