"""Unit tests for niah_benchmark.benchmark.run_benchmark (mocked boundaries)."""

import threading
import time

import pytest
from niah_benchmark.benchmark import run_benchmark
from niah_benchmark.events import BenchmarkStartedEvent, LogMessageEvent
from niah_benchmark.models import (
    BenchmarkCancelledError,
    BenchmarkConfig,
    ConfigurationError,
    ServerConnectionError,
)

from niah_benchmark import benchmark

SECRETS = {
    "ALPHA (start, 2%)": "ALPHA-111111",
    "BETA (mid-1, 35%)": "BETA-222222",
    "GAMMA (mid-2, 65%)": "GAMMA-333333",
    "DELTA (end, 95%)": "DELTA-444444",
}

ANSWER_WITH_TWO = (
    "Here are the codes: ALPHA-111111 and GAMMA-333333. "
    "The others were not found in the logs."
)


def make_config(**overrides) -> BenchmarkConfig:
    defaults = dict(
        base_url="http://srv:8888",
        target_tokens=1000,
        token_ratio=0.8,
        haystack_file=None,
        model=None,
        max_tokens=2048,
        gpu_id=0,
        log_glob="/nonexistent/*.log",
        reasoning_effort=None,
        output_path=None,
    )
    defaults.update(overrides)
    return BenchmarkConfig(**defaults)


def make_completion_data(answer=ANSWER_WITH_TWO, finish_reason="stop"):
    return {
        "choices": [
            {
                "message": {"content": answer, "reasoning_content": ""},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 5000,
            "completion_tokens": 64,
            "completion_tokens_details": {"reasoning_tokens": 16},
        },
        "timings": {"prompt_per_second": 400.0, "predicted_per_second": 20.0},
    }


@pytest.fixture
def bench_mocks(monkeypatch):
    """Patch every external boundary of run_benchmark; return a recorder."""
    recorded = {
        "haystack_calls": [],
        "completion_calls": [],
        "save_report_calls": [],
        "vram_calls": [],
    }

    monkeypatch.setattr(time, "time", lambda: 1000.0)
    monkeypatch.setattr(
        benchmark,
        "generate_multi_needle_haystack",
        lambda tokens, ratio, haystack_file=None, on_event=None: (
            recorded["haystack_calls"].append((tokens, ratio, haystack_file))
            or ("HAYSTACK BODY TEXT", dict(SECRETS))
        ),
    )
    monkeypatch.setattr(
        benchmark,
        "execute_chat_completion",
        lambda url, headers, payload, metrics, on_event=None, cancel_event=None: (
            recorded["completion_calls"].append((url, headers, payload))
            or make_completion_data()
        ),
    )
    monkeypatch.setattr(
        benchmark,
        "query_vram_snapshot",
        lambda gpu_id: recorded["vram_calls"].append(gpu_id) or None,
    )
    monkeypatch.setattr(benchmark, "monitor_progress_and_logs", lambda *a, **k: None)
    monkeypatch.setattr(benchmark, "monitor_vram_peak", lambda *a, **k: None)

    def fake_save_report(path, record):
        recorded["save_report_calls"].append((path, record))
        return len(recorded["save_report_calls"])

    monkeypatch.setattr(benchmark, "save_report", fake_save_report)
    return recorded


class TestRunBenchmarkValidation:
    @pytest.mark.parametrize("bad_ratio", [0, -0.5])
    def test_invalid_token_ratio_raises(self, monkeypatch, bench_mocks, bad_ratio):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")
        with pytest.raises(ConfigurationError, match="token-ratio"):
            run_benchmark(make_config(token_ratio=bad_ratio))
        assert bench_mocks["haystack_calls"] == []

    def test_missing_haystack_file_raises(self, monkeypatch, bench_mocks, tmp_path):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")
        missing = str(tmp_path / "nope.txt")
        with pytest.raises(ConfigurationError, match="not found"):
            run_benchmark(make_config(haystack_file=missing))

    def test_no_api_key_warns_and_sends_unauthenticated(self, monkeypatch, bench_mocks):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "")
        events = []
        result = run_benchmark(make_config(), on_event=events.append)

        assert any("unauthenticated" in w.lower() for w in result.warnings)
        assert any(
            isinstance(e, LogMessageEvent) and e.level == "warning" for e in events
        )
        _, headers, _ = bench_mocks["completion_calls"][0]
        assert "Authorization" not in headers

    def test_api_key_added_to_authorization_header(self, monkeypatch, bench_mocks):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-secret")
        run_benchmark(make_config())

        _, headers, _ = bench_mocks["completion_calls"][0]
        assert headers["Authorization"] == "Bearer sk-secret"

    def test_explicit_api_key_overrides_environment(self, monkeypatch, bench_mocks):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-from-env")
        run_benchmark(make_config(api_key="sk-from-gui"))

        _, headers, _ = bench_mocks["completion_calls"][0]
        assert headers["Authorization"] == "Bearer sk-from-gui"

    def test_explicit_empty_api_key_disables_env_fallback(
        self, monkeypatch, bench_mocks
    ):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-from-env")
        result = run_benchmark(make_config(api_key=""))

        _, headers, _ = bench_mocks["completion_calls"][0]
        assert "Authorization" not in headers
        assert any("unauthenticated" in w.lower() for w in result.warnings)


class TestRunBenchmarkExecution:
    def test_payload_fields_url_and_started_event(self, monkeypatch, bench_mocks):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "")
        events = []
        cfg = make_config(
            base_url="http://srv:8888/",
            model="test-model",
            reasoning_effort="high",
            max_tokens=512,
        )
        run_benchmark(cfg, on_event=events.append)

        url, _, payload = bench_mocks["completion_calls"][0]
        assert url == "http://srv:8888/v1/chat/completions"
        assert payload["model"] == "test-model"
        assert payload["reasoning_effort"] == "high"
        assert payload["max_tokens"] == 512
        assert payload["temperature"] == 0.0
        assert "HAYSTACK BODY TEXT" in payload["messages"][0]["content"]

        started = [e for e in events if isinstance(e, BenchmarkStartedEvent)]
        assert len(started) == 1
        assert started[0].model == "test-model"
        assert started[0].secrets == SECRETS

    def test_model_and_effort_omitted_when_not_set(self, monkeypatch, bench_mocks):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "")
        run_benchmark(make_config())

        _, _, payload = bench_mocks["completion_calls"][0]
        assert "model" not in payload
        assert "reasoning_effort" not in payload

    def test_connection_error_propagates_without_saving(
        self, monkeypatch, bench_mocks, tmp_path
    ):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")

        def boom(*args, **kwargs):
            raise ServerConnectionError("connection refused")

        monkeypatch.setattr(benchmark, "execute_chat_completion", boom)

        with pytest.raises(ServerConnectionError, match="connection refused"):
            run_benchmark(make_config(output_path=str(tmp_path / "r.json")))
        assert bench_mocks["save_report_calls"] == []

    def test_cancel_event_propagates(self, monkeypatch, bench_mocks):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")
        cancel_ev = threading.Event()
        cancel_ev.set()

        def cancelled(*args, **kwargs):
            raise BenchmarkCancelledError("cancelled")

        monkeypatch.setattr(benchmark, "execute_chat_completion", cancelled)

        with pytest.raises(BenchmarkCancelledError):
            run_benchmark(make_config(), cancel_event=cancel_ev)


class TestRunBenchmarkResults:
    def test_needle_verification_and_report_structure(
        self, monkeypatch, bench_mocks, tmp_path
    ):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")
        out_path = str(tmp_path / "report.json")
        res = run_benchmark(
            make_config(
                output_path=out_path,
                model="server-model",
                reasoning_effort="medium",
                target_tokens=2048,
            )
        )

        assert res.saved_total_runs == 1
        report = res.report
        assert report["model"] == "server-model"
        assert report["reasoning_effort"] == "medium"
        assert report["target_tokens"] == 2048
        assert report["prompt_tokens"] == 5000
        assert report["completion_tokens"] == 64
        assert report["reasoning_tokens"] == 16
        assert report["score"] == "2/4"
        assert report["passed_count"] == 2
        assert report["needles"]["ALPHA (start, 2%)"]["found"] is True
        assert report["needles"]["BETA (mid-1, 35%)"]["found"] is False

    def test_finish_reason_length_adds_warning(self, monkeypatch, bench_mocks):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")
        monkeypatch.setattr(
            benchmark,
            "execute_chat_completion",
            lambda *a, **kw: make_completion_data(finish_reason="length"),
        )
        res = run_benchmark(make_config(max_tokens=64))
        assert any("max_tokens" in w for w in res.warnings)

    def test_vram_report_and_high_utilization_warning(self, monkeypatch, bench_mocks):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")
        monkeypatch.setattr(
            benchmark,
            "query_vram_snapshot",
            lambda gpu_id: {
                "gpu_id": 0,
                "used_mb": 7800.0,
                "total_mb": 8000.0,
                "free_mb": 200.0,
                "utilization_pct": 97.5,
            },
        )
        res = run_benchmark(make_config())
        vram = res.report["vram"]
        assert vram["baseline_used_mb"] == 7800.0
        assert vram["peak_used_mb"] == 7800.0
        assert vram["delta_mb"] == 0.0
        assert any("95%" in w for w in res.warnings)
