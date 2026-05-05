import re
import time
import json

from functools import wraps


DEFAULT_MODEL_TAGS = [
    "x_gpt35_turbo",
    "x_gpt4_turbo",
    "x_gpt4o",
    "qwen-max-latest",
    "deepseek-chat",
]


class NonRetryableCaseError(Exception):
    """Raised for case-level data/format errors that retries will not fix."""


def load_model_tags(config_path, fallback_tags=None):
    fallback_tags = list(fallback_tags or DEFAULT_MODEL_TAGS)
    try:
        with open(config_path, "r", encoding="utf-8") as file:
            config_list = json.load(file)
    except (OSError, json.JSONDecodeError, TypeError):
        return fallback_tags

    tags = []
    for item in config_list:
        item_tags = item.get("tags") or []
        if isinstance(item_tags, list):
            for tag in item_tags:
                if isinstance(tag, str) and tag not in tags:
                    tags.append(tag)

    return tags or fallback_tags


def prase_json(text):
    flag = False
    if "```json" in text:
        json_match = re.search(r"```json(.*?)```", text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1).strip()
            json_data = json.loads(json_str)
            flag = True
    elif "```JSON" in text:
        json_match = re.search(r"```JSON(.*?)```", text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1).strip()
            json_data = json.loads(json_str)
            flag = True
    elif "```" in text:
        json_match = re.search(r"```(.*?)```", text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1).strip()
            json_data = json.loads(json_str)
            flag = True
    else:
        json_match = re.search(r"{.*?}", text, re.DOTALL)
        if json_match:
            json_str = json_match.group(0).strip()
            json_data = json.loads(json_str)
            flag = True
    if not flag:
        json_text = text.strip("```json\n").strip("\n```")
        json_data = json.loads(json_text)
    return json_data


def summarize_chat_history(chat_history, limit=3):
    if not chat_history:
        return "chat_history is empty"

    snippets = []
    for item in chat_history[-limit:]:
        name = item.get("name") or "anonymous"
        content = (item.get("content") or "").replace("\n", " ").strip()
        if len(content) > 160:
            content = f"{content[:157]}..."
        snippets.append(f"{name}: {content or '<empty>'}")
    return " | ".join(snippets)


def safe_total_cost_from_summary(summary):
    if not isinstance(summary, dict):
        return 0.0
    return summary.get("total_cost", 0) or 0.0


def safe_total_cost_from_result_cost(result_cost):
    if not isinstance(result_cost, dict):
        return 0.0
    usage = result_cost.get("usage_including_cached_inference")
    if not isinstance(usage, dict):
        return 0.0
    return usage.get("total_cost", 0) or 0.0


def require_specialist_payload(payload, expected_count, context):
    if not isinstance(payload, dict):
        raise NonRetryableCaseError(
            f"{context}: specialist selection payload is not a JSON object."
        )

    top_k_specialists = payload.get("top_k_specialists")
    if not isinstance(top_k_specialists, list):
        raise NonRetryableCaseError(
            f"{context}: specialist selection payload missing top_k_specialists list."
        )

    if len(top_k_specialists) != expected_count:
        raise NonRetryableCaseError(
            f"{context}: Expected {expected_count} specialists, got {len(top_k_specialists)}."
        )

    return top_k_specialists


def require_final_diagnosis_message(chat_history, context):
    if not chat_history:
        raise NonRetryableCaseError(
            f"{context}: No final diagnosis JSON found in chat history. Recent messages: chat_history is empty"
        )

    critic_output = [
        item
        for item in chat_history
        if '"Most Likely Diagnosis":' in ((item or {}).get("content") or "")
    ]
    if not critic_output:
        summary = summarize_chat_history(chat_history)
        raise NonRetryableCaseError(
            f"{context}: No final diagnosis JSON found in chat history. Recent messages: {summary}"
        )

    return critic_output[-1]["content"]


def simple_retry(max_attempts=100, delay=1, non_retry_exceptions=()):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except non_retry_exceptions:
                    raise
                except Exception as e:
                    if attempt < max_attempts - 1:
                        print(
                            f"Attempt {attempt + 1} failed: {str(e)}. Retrying in {delay} second..."
                        )
                        time.sleep(delay)
                    else:
                        print(
                            f"All {max_attempts} attempts failed. Last error: {str(e)}"
                        )
                        raise

        return wrapper

    return decorator
