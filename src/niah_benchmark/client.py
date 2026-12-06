import json
import re
import sys
import time

import requests

from niah_benchmark.telemetry import BenchmarkMetrics
from niah_benchmark.utils import get_api_key

# Some backends render thinking tags with inner spaces (`< think>`, `< /think>`),
# so both regexes tolerate optional whitespace inside the angle brackets.
THINK_OPEN_RE = re.compile(r"<\s*think\s*>")
THINK_TAG_RE = re.compile(r"<\s*think\s*>(.*?)<\s*/\s*think\s*>", re.DOTALL)


def extract_response_parts(message: dict) -> tuple[str, str]:
    """Separates final answer from reasoning trace (supports both API field and <think> tags)."""
    raw_content = (message.get("content") or "").strip()
    reasoning = (message.get("reasoning_content") or "").strip()

    if not reasoning and THINK_OPEN_RE.search(raw_content):
        think_match = THINK_TAG_RE.search(raw_content)
        if think_match:
            reasoning = think_match.group(1).strip()
            raw_content = THINK_TAG_RE.sub("", raw_content).strip()
        else:
            # Unclosed tag: everything after the opening tag is the trace.
            open_match = THINK_OPEN_RE.match(raw_content)
            if open_match:
                reasoning = raw_content[open_match.end() :].strip()
                raw_content = ""

    return raw_content, reasoning


def execute_chat_completion(
    api_url: str,
    headers: dict,
    base_payload: dict,
    metrics: BenchmarkMetrics,
) -> dict:
    """Executes streaming chat completion with automatic fallback to non-streaming JSON."""
    stream_payload = {
        **base_payload,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    response = requests.post(
        api_url, json=stream_payload, headers=headers, stream=True, timeout=None
    )

    # Fallback if endpoint rejects stream or stream_options (e.g. HTTP 400/422)
    if response.status_code in (400, 422):
        response.close()
        fallback_resp = requests.post(
            api_url, json=base_payload, headers=headers, timeout=None
        )
        fallback_resp.raise_for_status()
        return fallback_resp.json()

    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "").lower()
    if "application/json" in content_type and "text/event-stream" not in content_type:
        return response.json()

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict = {}
    timings: dict = {}

    for raw_line in response.iter_lines():
        if not raw_line:
            continue
        line = raw_line.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue

        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break

        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        if chunk.get("usage"):
            usage = chunk["usage"]
        if chunk.get("timings"):
            timings = chunk["timings"]

        choices = chunk.get("choices") or []
        if not choices:
            continue

        choice = choices[0]
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]

        delta = choice.get("delta") or {}
        c_piece = delta.get("content") or ""
        r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""

        if c_piece or r_piece:
            with metrics.lock:
                if metrics.first_token_time is None:
                    metrics.first_token_time = time.time()
                metrics.stream_chunks += 1

        if c_piece:
            content_parts.append(c_piece)
        if r_piece:
            reasoning_parts.append(r_piece)

    return {
        "choices": [
            {
                "message": {
                    "content": "".join(content_parts),
                    "reasoning_content": "".join(reasoning_parts),
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
        "timings": timings,
    }


def list_available_models(base_url: str) -> None:
    models_url = f"{base_url.rstrip('/')}/v1/models"
    api_key = get_api_key()

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        response = requests.get(models_url, headers=headers, timeout=15)
        response.raise_for_status()
        payload = response.json()
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Failed to fetch models from {models_url}: {e}", file=sys.stderr)
        sys.exit(1)

    models = payload.get("data") or []
    if not models:
        print(f"[*] Endpoint {models_url} returned an empty model list.")
        return

    print(f"[*] Available models at {base_url}:")
    for item in models:
        model_id = item.get("id", "<unknown>")
        meta = item.get("meta") or {}

        # Extract context length across common OpenAI-compatible server formats
        ctx = (
            meta.get("n_ctx")
            or meta.get("n_ctx_train")
            or item.get("context_length")
            or item.get("max_model_len")
            or item.get("max_context_length")
        )

        if ctx:
            print(f"  • {model_id}  (context: {int(ctx):,} tokens)")
        else:
            print(f"  • {model_id}")
