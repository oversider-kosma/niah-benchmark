"""Unit tests for niah_benchmark.client."""

import json
import threading
import time

import pytest
import requests
from niah_benchmark.client import (
    execute_chat_completion,
    extract_response_parts,
    list_available_models,
)
from niah_benchmark.events import StreamDeltaEvent
from niah_benchmark.models import (
    BenchmarkCancelledError,
    ModelInfo,
    ServerConnectionError,
)
from niah_benchmark.telemetry import BenchmarkMetrics


class FakeResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(
        self,
        status_code=200,
        json_data=None,
        lines=None,
        headers=None,
    ):
        self.status_code = status_code
        self._json = json_data
        self._lines = lines or []
        self.headers = headers if headers is not None else {}
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(
                f"{self.status_code} error", response=self
            )

    def json(self):
        return self._json

    def iter_lines(self):
        yield from self._lines

    def close(self):
        self.closed = True


def make_metrics(start_time=1000.0):
    return BenchmarkMetrics(start_time=start_time)


def sse_line(payload) -> bytes:
    return b"data: " + json.dumps(payload).encode("utf-8")


class TestExtractResponseParts:
    def test_plain_content_and_reasoning_fields(self):
        msg = {"content": "the answer", "reasoning_content": "the thinking"}
        assert extract_response_parts(msg) == ("the answer", "the thinking")

    def test_empty_and_none_values(self):
        assert extract_response_parts({}) == ("", "")
        assert extract_response_parts({"content": None, "reasoning_content": None}) == (
            "",
            "",
        )

    def test_think_tags_extracted(self):
        msg = {"content": "< think>line1\nline2< /think>final answer"}
        assert extract_response_parts(msg) == ("final answer", "line1\nline2")

    def test_unclosed_think_tag(self):
        msg = {"content": "< think>only reasoning, never closed"}
        assert extract_response_parts(msg) == ("", "only reasoning, never closed")

    def test_reasoning_field_wins_over_tags(self):
        msg = {
            "content": "< think>tagged< /think>answer",
            "reasoning_content": "field reasoning",
        }
        assert extract_response_parts(msg) == (
            "< think>tagged< /think>answer",
            "field reasoning",
        )


class TestExecuteChatCompletion:
    def test_sse_stream_assembles_parts_and_emits_deltas(self, monkeypatch):
        monkeypatch.setattr(time, "time", lambda: 42.0)

        lines = [
            b"",
            b": keep-alive comment",
            b"data: not-json{{",
            sse_line({"choices": [{"delta": {"reasoning_content": "Hmm... "}}]}),
            sse_line({"choices": [{"delta": {"content": "Hello"}}]}),
            sse_line({"choices": [{"delta": {"content": " world"}}]}),
            sse_line(
                {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                    "timings": {"prompt_per_second": 100.0},
                }
            ),
            b"data: [DONE]",
            sse_line({"choices": [{"delta": {"content": "AFTER-DONE"}}]}),
        ]
        response = FakeResponse(
            status_code=200,
            lines=lines,
            headers={"Content-Type": "text/event-stream"},
        )
        monkeypatch.setattr(requests, "post", lambda url, **kw: response)

        events = []
        metrics = make_metrics()
        result = execute_chat_completion(
            "http://srv/v1/chat/completions",
            {"Content-Type": "application/json"},
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
            metrics,
            on_event=events.append,
        )

        message = result["choices"][0]["message"]
        assert message["content"] == "Hello world"
        assert message["reasoning_content"] == "Hmm... "
        assert result["choices"][0]["finish_reason"] == "stop"
        assert metrics.first_token_time == 42.0
        assert metrics.stream_chunks == 3
        assert len(events) == 3
        assert isinstance(events[0], StreamDeltaEvent)
        assert events[0].reasoning_delta == "Hmm... "
        assert events[1].content_delta == "Hello"
        assert response.closed is True

    def test_cancel_event_aborts_stream(self, monkeypatch):
        cancel_ev = threading.Event()
        cancel_ev.set()
        lines = [sse_line({"choices": [{"delta": {"content": "chunk"}}]})]
        response = FakeResponse(
            status_code=200, lines=lines, headers={"Content-Type": "text/event-stream"}
        )
        monkeypatch.setattr(requests, "post", lambda url, **kw: response)

        with pytest.raises(BenchmarkCancelledError):
            execute_chat_completion(
                "http://srv", {}, {}, make_metrics(), cancel_event=cancel_ev
            )
        assert response.closed is True

    @pytest.mark.parametrize("status_code", [400, 422])
    def test_fallback_to_non_streaming_on_400_422(self, monkeypatch, status_code):
        stream_resp = FakeResponse(status_code=status_code)
        fallback_payload = {"choices": [{"message": {"content": "ok"}}]}
        fallback_resp = FakeResponse(status_code=200, json_data=fallback_payload)

        calls = []

        def fake_post(url, **kwargs):
            calls.append(kwargs)
            return stream_resp if len(calls) == 1 else fallback_resp

        monkeypatch.setattr(requests, "post", fake_post)

        base_payload = {"messages": [{"role": "user", "content": "hi"}]}
        result = execute_chat_completion("http://srv", {}, base_payload, make_metrics())

        assert result == fallback_payload
        assert stream_resp.closed is True
        assert "stream" not in calls[1]["json"]

    def test_http_error_raises_server_connection_error(self, monkeypatch):
        response = FakeResponse(status_code=500)
        monkeypatch.setattr(requests, "post", lambda url, **kw: response)

        with pytest.raises(ServerConnectionError, match="HTTP 500"):
            execute_chat_completion("http://srv", {}, {}, make_metrics())


class TestListAvailableModels:
    def test_returns_structured_models_with_context(self, monkeypatch):
        monkeypatch.setattr("niah_benchmark.client.get_api_key", lambda: "sk-test")
        payload = {
            "data": [
                {"id": "model-a", "meta": {"n_ctx": 4096}},
                {"id": "model-b", "context_length": 8192},
                {"id": "model-c"},
                {"id": "model-d", "max_model_len": 2048},
            ]
        }
        calls = []

        def fake_get(url, **kwargs):
            calls.append((url, kwargs))
            return FakeResponse(status_code=200, json_data=payload)

        monkeypatch.setattr(requests, "get", fake_get)

        models = list_available_models("http://srv:8888/")
        assert calls[0][0] == "http://srv:8888/v1/models"
        assert calls[0][1]["headers"]["Authorization"] == "Bearer sk-test"
        assert models == [
            ModelInfo(id="model-a", context_length=4096),
            ModelInfo(id="model-b", context_length=8192),
            ModelInfo(id="model-c", context_length=None),
            ModelInfo(id="model-d", context_length=2048),
        ]

    def test_request_error_raises_server_connection_error(self, monkeypatch):
        monkeypatch.setattr("niah_benchmark.client.get_api_key", lambda: "")

        def fake_get(url, **kwargs):
            raise requests.exceptions.ConnectionError("boom")

        monkeypatch.setattr(requests, "get", fake_get)

        with pytest.raises(ServerConnectionError, match="Failed to fetch models"):
            list_available_models("http://srv")

    def test_explicit_api_key_overrides_and_empty_clears_auth(self, monkeypatch):
        monkeypatch.setattr("niah_benchmark.client.get_api_key", lambda: "sk-env")
        calls = []

        def fake_get(url, **kwargs):
            calls.append(kwargs)
            return FakeResponse(status_code=200, json_data={"data": []})

        monkeypatch.setattr(requests, "get", fake_get)

        list_available_models("http://srv", api_key="sk-gui")
        assert calls[0]["headers"]["Authorization"] == "Bearer sk-gui"

        list_available_models("http://srv", api_key="")
        assert "Authorization" not in calls[1]["headers"]
