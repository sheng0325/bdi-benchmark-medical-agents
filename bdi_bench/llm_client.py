"""LLM client utilities for OpenAI-compatible APIs (DeepSeek/Qwen/etc.)."""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import dataclasses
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
    max_output_tokens_cap: Optional[int] = None
    request_interval_sec: float = 0.0
    retry_cooldown_initial_sec: float = 0.0
    retry_cooldown_max_sec: float = 0.0
    log_retries: bool = True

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
        if (val.startswith('"') and val.endswith('"')) or (
            val.startswith("'") and val.endswith("'")
        ):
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


def load_llm_config_by_tag(tag: str, config_list_path: str, **overrides) -> LLMConfig:
    """Load LLMConfig from configs/config_list.json by tag lookup."""
    with open(config_list_path, "r", encoding="utf-8") as f:
        entries = json.load(f)
    for entry in entries:
        if tag in entry.get("tags", []):
            return LLMConfig(
                provider="compatible",
                model=entry["model"],
                base_url=entry["base_url"],
                api_key=entry.get("api_key"),
                timeout=int(overrides.get("timeout", 120)),
                temperature=float(overrides.get("temperature", 0.0)),
                max_retries=int(overrides.get("max_retries", 3)),
                max_output_tokens=int(overrides.get("max_output_tokens", 1800)),
                max_output_tokens_cap=(
                    int(overrides["max_output_tokens_cap"])
                    if overrides.get("max_output_tokens_cap") is not None
                    else None
                ),
                request_interval_sec=float(overrides.get("request_interval_sec", 0.0)),
                retry_cooldown_initial_sec=float(
                    overrides.get("retry_cooldown_initial_sec", 0.0)
                ),
                retry_cooldown_max_sec=float(
                    overrides.get("retry_cooldown_max_sec", 0.0)
                ),
                log_retries=bool(overrides.get("log_retries", True)),
            )
    raise ValueError("Tag '{}' not found in {}".format(tag, config_list_path))


def _load_yaml_or_json(config_path: str) -> Dict[str, Any]:
    """Load config from YAML or JSON file."""
    with open(config_path, "r", encoding="utf-8") as f:
        text = f.read()
    if config_path.endswith(".json"):
        return json.loads(text)
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text)
    except Exception:
        return _parse_simple_yaml(text)


def _resolve_config_list_path(config_list_path: str, config_dir: str) -> str:
    """Resolve config_list.json path (support relative path)."""
    if not os.path.isabs(config_list_path):
        # Try relative to config file directory first
        candidate = os.path.join(config_dir, config_list_path)
        if os.path.exists(candidate):
            return candidate
        # Try relative to current working directory
        if os.path.exists(config_list_path):
            return config_list_path
    return config_list_path


def load_model_config(config_path: str) -> LLMConfig:
    """Load model config from YAML/JSON file.

    支持两种模式：
    1. Tag 模式（推荐）：YAML 中有 model_tag 字段
       - 从 config_list.json 加载 API 配置（model, api_key, base_url）
       - 从 YAML 加载运行时参数（temperature, timeout 等）
    2. 直接模式：YAML 中直接定义 model/api_key/base_url
       - 所有配置都从 YAML 加载
    """
    data = _load_yaml_or_json(config_path)
    config_dir = os.path.dirname(os.path.abspath(config_path))

    # Tag 模式：从 config_list.json 加载 API 配置
    model_tag = data.get("model_tag")
    if model_tag:
        config_list_path = data.get("config_list_path", "configs/config_list.json")
        config_list_path = _resolve_config_list_path(config_list_path, config_dir)

        # 从 config_list.json 加载 API 配置
        with open(config_list_path, "r", encoding="utf-8") as f:
            entries = json.load(f)

        selected = None
        for entry in entries:
            tags = entry.get("tags") or []
            if isinstance(tags, list) and model_tag in tags:
                selected = entry
                break

        if not selected:
            raise ValueError(
                "Tag '{}' not found in {}".format(model_tag, config_list_path)
            )

        return LLMConfig(
            provider="compatible",
            model=str(selected.get("model", "")),
            base_url=str(selected.get("base_url", "")).rstrip("/"),
            api_key=selected.get("api_key"),
            timeout=int(data.get("timeout", 120)),
            temperature=float(data.get("temperature", 0.0)),
            max_retries=int(data.get("max_retries", 3)),
            max_output_tokens=int(data.get("max_output_tokens", 1800)),
            max_output_tokens_cap=(
                int(data["max_output_tokens_cap"])
                if data.get("max_output_tokens_cap") is not None
                else None
            ),
            request_interval_sec=float(data.get("request_interval_sec", 0.0)),
            retry_cooldown_initial_sec=float(data.get("retry_cooldown_initial_sec", 0.0)),
            retry_cooldown_max_sec=float(data.get("retry_cooldown_max_sec", 0.0)),
            log_retries=bool(data.get("log_retries", True)),
        )

    # 直接模式：从 YAML 加载所有配置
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
        max_output_tokens_cap=(
            int(data["max_output_tokens_cap"])
            if data.get("max_output_tokens_cap") is not None
            else None
        ),
        request_interval_sec=float(data.get("request_interval_sec", 0.0)),
        retry_cooldown_initial_sec=float(data.get("retry_cooldown_initial_sec", 0.0)),
        retry_cooldown_max_sec=float(data.get("retry_cooldown_max_sec", 0.0)),
        log_retries=bool(data.get("log_retries", True)),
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


def _env_bool(name: str) -> Optional[bool]:
    raw = os.environ.get(name)
    if raw is None:
        return None
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return None


def _should_log_retries(cfg: LLMConfig) -> bool:
    env_override = _env_bool("BDI_LLM_LOG_RETRIES")
    if env_override is not None:
        return env_override
    return bool(cfg.log_retries)


def _finish_reason(resp: Dict[str, Any]) -> Optional[str]:
    choice = (resp.get("choices") or [{}])[0]
    reason = choice.get("finish_reason")
    return str(reason) if reason is not None else None


def _looks_truncated_json(raw: str) -> bool:
    if raw is None:
        return False
    text = raw.strip()
    if not text:
        return False
    if "{" not in text:
        return False
    if text.count("{") > text.count("}"):
        return True
    if text.count("[") > text.count("]"):
        return True
    return text[-1] not in {"}", "]"}


def _expanded_token_budget(current: int, cap: Optional[int]) -> int:
    current = max(int(current or 0), 1)
    effective_cap = int(cap) if cap is not None else current * 4
    if effective_cap <= current:
        return current
    return min(current * 2, effective_cap)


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
    req.add_header("Accept", "application/json")
    req.add_header(
        "User-Agent",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 Chrome/120 Safari/537.36",
    )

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
    retries = (
        max_retries_override
        if max_retries_override is not None
        else model_cfg.max_retries
    )
    last_error = None
    total_retry = 0
    json_repair_applied = False
    error_history = []
    token_budget_expanded = False
    current_cfg = model_cfg

    for attempt in range(retries + 1):
        total_retry = attempt
        try:
            if current_cfg.request_interval_sec > 0:
                time.sleep(current_cfg.request_interval_sec)
            resp = _chat_completion(
                current_cfg, system_prompt=system_prompt, user_prompt=prompt
            )
            content = resp.get("choices", [{}])[0].get("message", {}).get("content", "")
            finish_reason = _finish_reason(resp)
            obj, repaired = _extract_json_text(content)
            json_repair_applied = json_repair_applied or repaired
            if obj is None:
                if finish_reason == "length" or _looks_truncated_json(content):
                    last_error = "json_truncated_length"
                    next_budget = _expanded_token_budget(
                        current_cfg.max_output_tokens,
                        current_cfg.max_output_tokens_cap,
                    )
                    if next_budget > current_cfg.max_output_tokens:
                        current_cfg = dataclasses.replace(
                            current_cfg, max_output_tokens=next_budget
                        )
                        token_budget_expanded = True
                else:
                    last_error = "json_parse_failed"
                error_history.append(last_error)
                continue
            meta = {
                "ok": True,
                "schema_name": schema_name,
                "retry_count": attempt,
                "json_repair_applied": json_repair_applied,
                "token_budget_expanded": token_budget_expanded,
                "max_output_tokens_used": current_cfg.max_output_tokens,
                "error_type": None,
                "error_history": error_history,
                "raw_content": content,
                "usage": resp.get("usage"),
                "finish_reason": finish_reason,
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

        if attempt < retries:
            cooldown = _retry_cooldown_seconds(current_cfg, attempt)
            if _should_log_retries(current_cfg):
                print(
                    "[LLM retry] schema={} retry {}/{} after {}; cooling down {:.1f}s".format(
                        schema_name,
                        attempt + 1,
                        retries,
                        last_error,
                        cooldown,
                    ),
                    file=sys.stderr,
                    flush=True,
                )
            if cooldown > 0:
                time.sleep(cooldown)

    meta = {
        "ok": False,
        "schema_name": schema_name,
        "retry_count": total_retry,
        "json_repair_applied": json_repair_applied,
        "token_budget_expanded": token_budget_expanded,
        "max_output_tokens_used": current_cfg.max_output_tokens,
        "error_type": last_error,
        "error_history": error_history,
        "raw_content": None,
        "usage": None,
    }
    return None, meta


def _retry_cooldown_seconds(cfg: LLMConfig, failed_attempt_index: int) -> float:
    initial = max(float(cfg.retry_cooldown_initial_sec or 0.0), 0.0)
    if initial <= 0:
        return 0.0
    cooldown = initial * (2 ** max(failed_attempt_index, 0))
    max_cooldown = max(float(cfg.retry_cooldown_max_sec or 0.0), 0.0)
    if max_cooldown > 0:
        cooldown = min(cooldown, max_cooldown)
    return cooldown
