"""Unit tests for niah_benchmark.client."""

import json
import time

import pytest
import requests

from niah_benchmark.client import (
    execute_chat_completion,
    extract_response_parts,
    list_available_models,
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
        self.raise_called = False

    def raise_for_status(self):
        self.raise_called = True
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


# ---------------------------------------------------------------------------
# extract_response_parts
# ---------------------------------------------------------------------------


class TestExtractResponseParts:
    def test_plain_content_and_reasoning_fields(self):
        msg = {"content": "the answer", "reasoning_content": "the thinking"}
        assert extract_response_parts(msg) == ("the answer", "the thinking")

    def test_empty_dict(self):
        assert extract_response_parts({}) == ("", "")

    def test_none_values_become_empty_strings(self):
        assert extract_response_parts({"content": None, "reasoning_content": None}) == (
            "",
            "",
        )

    def test_content_stripped(self):
        assert extract_response_parts({"content": "  hi  "}) == ("hi", "")

    def test_think_tags_extracted(self):
        msg = {"content": "< think>inner monologue< /think>final answer"}
        content, reasoning = extract_response_parts(msg)
        assert reasoning == "inner monologue"
        assert content == "final answer"

    def test_think_tags_multiline(self):
        msg = {"content": "< think>line1\nline2< /think>done"}
        content, reasoning = extract_response_parts(msg)
        assert reasoning == "line1\nline2"
        assert content == "done"

    def test_unclosed_think_tag(self):
        msg = {"content": "< think>only reasoning, never closed"}
        content, reasoning = extract_response_parts(msg)
        assert reasoning == "only reasoning, never closed"
        assert content == ""

    def test_reasoning_field_wins_over_tags(self):
        msg = {
            "content": "< think>tagged< /think>answer",
            "reasoning_content": "field reasoning",
        }
        content, reasoning = extract_response_parts(msg)
        assert reasoning == "field reasoning"
        assert content == "< think>tagged< /think>answer"

    def test_no_tags_plain_content_untouched(self):
        msg = {"content": "just < not a tag> text"}
        assert extract_response_parts(msg) == ("just < not a tag> text", "")


# ---------------------------------------------------------------------------
# execute_chat_completion
# ---------------------------------------------------------------------------


def sse_line(payload) -> bytes:
    return b"data: " + json.dumps(payload).encode("utf-8")


class TestExecuteChatCompletion:
    def test_sse_stream_assembles_content_reasoning_usage_timings(
        self, monkeypatch
    ):
        monkeypatch.setattr(time, "time", lambda: 42.0)

        lines = [
            b"",  # empty line -> skipped
            b": keep-alive comment",  # no data: prefix -> skipped
            b"data: not-json{{",  # broken JSON -> skipped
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

        posts = []

        def fake_post(url, **kwargs):
            posts.append((url, kwargs))
            return response

        monkeypatch.setattr(requests, "post", fake_post)

        metrics = make_metrics()
        result = execute_chat_completion(
            "http://srv/v1/chat/completions",
            {"Content-Type": "application/json"},
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
            metrics,
        )

        message = result["choices"][0]["message"]
        assert message["content"] == "Hello world"
        assert message["reasoning_content"] == "Hmm... "
        assert result["choices"][0]["finish_reason"] == "stop"
        assert result["usage"]["prompt_tokens"] == 10
        assert result["timings"]["prompt_per_second"] == 100.0

        # Stream request was sent with stream flags merged into the payload.
        url, kwargs = posts[0]
        assert url == "http://srv/v1/chat/completions"
        assert kwargs["stream"] is True
        assert kwargs["json"]["stream_options"] == {"include_usage": True}

        # Metrics updated once per content/reasoning delta chunk.
        assert metrics.first_token_time == 42.0
        assert metrics.stream_chunks == 3

    def test_reasoning_alias_field_supported(self, monkeypatch):
        lines = [sse_line({"choices": [{"delta": {"reasoning": "alias thinking"}}]})]
        response = FakeResponse(
            status_code=200, lines=lines, headers={"Content-Type": "text/event-stream"}
        )
        monkeypatch.setattr(requests, "post", lambda url, **kw: response)

        result = execute_chat_completion(
            "http://srv", {}, {"messages": []}, make_metrics()
        )
        assert result["choices"][0]["message"]["reasoning_content"] == "alias thinking"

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

        metrics = make_metrics()
        base_payload = {"messages": [{"role": "user", "content": "hi"}]}
        result = execute_chat_completion("http://srv", {}, base_payload, metrics)

        assert result == fallback_payload
        assert stream_resp.closed is True
        # Fallback request must NOT contain streaming flags.
        assert "stream" not in calls[1]["json"]
        assert calls[1]["json"] == base_payload
        assert "stream" in calls[0]["json"]

    def test_fallback_raises_on_error(self, monkeypatch):
        stream_resp = FakeResponse(status_code=400)
        fallback_resp = FakeResponse(status_code=500)

        responses = [stream_resp, fallback_resp]

        def fake_post(url, **kwargs):
            return responses.pop(0)

        monkeypatch.setattr(requests, "post", fake_post)

        with pytest.raises(requests.exceptions.HTTPError):
            execute_chat_completion("http://srv", {}, {}, make_metrics())

    def test_direct_json_response_skips_stream_parsing(self, monkeypatch):
        payload = {"choices": [{"message": {"content": "direct"}}]}
        response = FakeResponse(
            status_code=200,
            json_data=payload,
            headers={"Content-Type": "application/json"},
        )
        monkeypatch.setattr(requests, "post", lambda url, **kw: response)

        result = execute_chat_completion("http://srv", {}, {}, make_metrics())
        assert result == payload

    def test_http_error_propagates(self, monkeypatch):
        response = FakeResponse(status_code=500)
        monkeypatch.setattr(requests, "post", lambda url, **kw: response)

        with pytest.raises(requests.exceptions.HTTPError):
            execute_chat_completion("http://srv", {}, {}, make_metrics())

    def test_metrics_untouched_for_usage_only_chunk(self, monkeypatch):
        lines = [
            sse_line({"usage": {"prompt_tokens": 5}, "choices": []}),
            b"data: [DONE]",
        ]
        response = FakeResponse(
            status_code=200, lines=lines, headers={"Content-Type": "text/event-stream"}
        )
        monkeypatch.setattr(requests, "post", lambda url, **kw: response)

        metrics = make_metrics()
        result = execute_chat_completion("http://srv", {}, {}, metrics)
        assert result["usage"] == {"prompt_tokens": 5}
        assert metrics.first_token_time is None
        assert metrics.stream_chunks == 0


# ---------------------------------------------------------------------------
# list_available_models
# ---------------------------------------------------------------------------


class TestListAvailableModels:
    def _patch_get(self, monkeypatch, response=None, exc=None):
        calls = []

        def fake_get(url, **kwargs):
            calls.append((url, kwargs))
            if exc:
                raise exc
            return response

        monkeypatch.setattr(requests, "get", fake_get)
        return calls

    def test_renders_models_with_context(self, monkeypatch, capsys):
        monkeypatch.setattr(
            "niah_benchmark.client.get_api_key", lambda: "sk-test"
        )
        payload = {
            "data": [
                {"id": "model-a", "meta": {"n_ctx": 4096}},
                {"id": "model-b", "context_length": 8192},
                {"id": "model-c"},
                {"id": "model-d", "max_model_len": 2048},
            ]
        }
        calls = self._patch_get(
            monkeypatch,
            FakeResponse(status_code=200, json_data=payload),
        )

        list_available_models("http://srv:8888")

        url, kwargs = calls[0]
        assert url == "http://srv:8888/v1/models"
        assert kwargs["headers"]["Authorization"] == "Bearer sk-test"

        out = capsys.readouterr().out
        assert "model-a" in out and "4,096" in out
        assert "model-b" in out and "8,192" in out
        assert "model-c" in out
        assert "model-d" in out and "2,048" in out

    def test_trailing_slash_in_base_url(self, monkeypatch):
        monkeypatch.setattr("niah_benchmark.client.get_api_key", lambda: "")
        calls = self._patch_get(
            monkeypatch, FakeResponse(status_code=200, json_data={"data": []})
        )

        list_available_models("http://srv:8888/")

        assert calls[0][0] == "http://srv:8888/v1/models"

    def test_no_authorization_header_without_key(self, monkeypatch):
        monkeypatch.setattr("niah_benchmark.client.get_api_key", lambda: "")
        calls = self._patch_get(
            monkeypatch, FakeResponse(status_code=200, json_data={"data": []})
        )

        list_available_models("http://srv")

        assert "Authorization" not in calls[0][1]["headers"]

    def test_empty_model_list_message(self, monkeypatch, capsys):
        monkeypatch.setattr("niah_benchmark.client.get_api_key", lambda: "")
        self._patch_get(
            monkeypatch, FakeResponse(status_code=200, json_data={"data": []})
        )

        assert list_available_models("http://srv") is None
        assert "empty model list" in capsys.readouterr().out

    def test_missing_data_key_treated_as_empty(self, monkeypatch, capsys):
        monkeypatch.setattr("niah_benchmark.client.get_api_key", lambda: "")
        self._patch_get(
            monkeypatch, FakeResponse(status_code=200, json_data={})
        )

        list_available_models("http://srv")
        assert "empty model list" in capsys.readouterr().out

    def test_request_error_exits_with_code_1(self, monkeypatch, capsys):
        monkeypatch.setattr("niah_benchmark.client.get_api_key", lambda: "")
        self._patch_get(
            monkeypatch, exc=requests.exceptions.ConnectionError("boom")
        )

        with pytest.raises(SystemExit) as excinfo:
            list_available_models("http://srv")

        assert excinfo.value.code == 1
        err = capsys.readouterr().err
        assert "Failed to fetch models" in err
        assert "boom" in err

    def test_model_without_id_shows_unknown(self, monkeypatch, capsys):
        monkeypatch.setattr("niah_benchmark.client.get_api_key", lambda: "")
        self._patch_get(
            monkeypatch,
            FakeResponse(status_code=200, json_data={"data": [{"meta": {}}]}),
        )

        list_available_models("http://srv")
        assert "<unknown>" in capsys.readouterr().out