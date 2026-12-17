import json
import re
import threading
import time
from collections.abc import Callable

import requests

from niah_benchmark.events import BenchmarkEvent, StreamDeltaEvent
from niah_benchmark.models import (
    BenchmarkCancelledError,
    ModelInfo,
    ServerConnectionError,
)
from niah_benchmark.telemetry import BenchmarkMetrics
from niah_benchmark.utils import get_api_key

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
    on_event: Callable[[BenchmarkEvent], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Executes streaming chat completion with automatic fallback to non-streaming JSON."""
    stream_payload = {
        **base_payload,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    try:
        response = requests.post(
            api_url, json=stream_payload, headers=headers, stream=True, timeout=None
        )
    except requests.exceptions.RequestException as e:
        raise ServerConnectionError(f"Request failed: {e}") from e

    try:
        if response.status_code in (400, 422):
            response.close()
            try:
                fallback_resp = requests.post(
                    api_url, json=base_payload, headers=headers, timeout=None
                )
                fallback_resp.raise_for_status()
                return fallback_resp.json()
            except requests.exceptions.RequestException as e:
                raise ServerConnectionError(f"Fallback request failed: {e}") from e

        try:
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise ServerConnectionError(
                f"Server returned HTTP {response.status_code}: {e}"
            ) from e

        content_type = response.headers.get("Content-Type", "").lower()
        if (
            "application/json" in content_type
            and "text/event-stream" not in content_type
        ):
            return response.json()

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason: str | None = None
        usage: dict = {}
        timings: dict = {}

        for raw_line in response.iter_lines():
            if cancel_event and cancel_event.is_set():
                raise BenchmarkCancelledError("Benchmark cancelled during generation.")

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

                if on_event:
                    on_event(
                        StreamDeltaEvent(
                            content_delta=c_piece,
                            reasoning_delta=r_piece,
                        )
                    )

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
    except requests.exceptions.RequestException as e:
        if cancel_event and cancel_event.is_set():
            raise BenchmarkCancelledError("Benchmark cancelled by user.") from e
        raise ServerConnectionError(f"Stream interrupted: {e}") from e
    finally:
        response.close()


def list_available_models(base_url: str, api_key: str | None = None) -> list[ModelInfo]:
    """Queries the endpoint for available models and returns structured ModelInfo items."""
    models_url = f"{base_url.rstrip('/')}/v1/models"
    resolved_key = get_api_key() if api_key is None else api_key.strip()

    headers = {"Content-Type": "application/json"}
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"

    try:
        response = requests.get(models_url, headers=headers, timeout=15)
        response.raise_for_status()
        payload = response.json()
    except requests.exceptions.RequestException as e:
        raise ServerConnectionError(
            f"Failed to fetch models from {models_url}: {e}"
        ) from e

    result: list[ModelInfo] = []
    for item in payload.get("data") or []:
        model_id = item.get("id", "<unknown>")
        meta = item.get("meta") or {}
        ctx = (
            meta.get("n_ctx")
            or meta.get("n_ctx_train")
            or item.get("context_length")
            or item.get("max_model_len")
            or item.get("max_context_length")
        )
        result.append(
            ModelInfo(
                id=model_id,
                context_length=int(ctx) if ctx else None,
            )
        )
    return result
