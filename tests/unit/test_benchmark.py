"""Unit tests for niah_benchmark.benchmark.run_benchmark (mocked boundaries)."""

import argparse
import time

import pytest
import requests

from niah_benchmark import benchmark
from niah_benchmark.benchmark import run_benchmark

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


def make_args(**overrides):
    defaults = dict(
        base_url="http://srv:8888",
        tokens=1000,
        token_ratio=0.8,
        haystack_file=None,
        model=None,
        max_tokens=2048,
        gpu_id=0,
        log_glob="/nonexistent/*.log",
        verbose=False,
        reasoning_effort=None,
        output=None,
        silent=False,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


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
        lambda tokens, ratio, haystack_file=None: recorded["haystack_calls"].append(
            (tokens, ratio, haystack_file)
        )
        or ("HAYSTACK BODY TEXT", dict(SECRETS)),
    )
    monkeypatch.setattr(
        benchmark,
        "execute_chat_completion",
        lambda url, headers, payload, metrics: recorded["completion_calls"].append(
            (url, headers, payload)
        )
        or make_completion_data(),
    )
    monkeypatch.setattr(
        benchmark,
        "query_vram_snapshot",
        lambda gpu_id: recorded["vram_calls"].append(gpu_id) or None,
    )
    # Monitor threads become no-ops.
    monkeypatch.setattr(benchmark, "monitor_progress_and_logs", lambda *a, **k: None)
    monkeypatch.setattr(benchmark, "monitor_vram_peak", lambda *a, **k: None)

    def fake_save_report(path, record):
        recorded["save_report_calls"].append((path, record))

    monkeypatch.setattr(benchmark, "save_report", fake_save_report)
    return recorded


class TestRunBenchmarkValidation:
    def test_token_ratio_zero_exits(self, monkeypatch, bench_mocks, capsys):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")
        with pytest.raises(SystemExit) as excinfo:
            run_benchmark(make_args(token_ratio=0))
        assert excinfo.value.code == 1
        assert "token-ratio" in capsys.readouterr().err
        # Haystack generation never reached.
        assert bench_mocks["haystack_calls"] == []

    def test_token_ratio_negative_exits(self, monkeypatch, bench_mocks):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")
        with pytest.raises(SystemExit) as excinfo:
            run_benchmark(make_args(token_ratio=-0.5))
        assert excinfo.value.code == 1

    def test_missing_haystack_file_exits(self, monkeypatch, bench_mocks, tmp_path, capsys):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")
        missing = str(tmp_path / "nope.txt")
        with pytest.raises(SystemExit) as excinfo:
            run_benchmark(make_args(haystack_file=missing))
        assert excinfo.value.code == 1
        assert "not found" in capsys.readouterr().err

    def test_no_api_key_warns_and_sends_unauthenticated(
        self, monkeypatch, bench_mocks, capsys
    ):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "")
        run_benchmark(make_args())

        out = capsys.readouterr().out
        assert "Warning" in out
        assert "unauthenticated" in out.lower()

        _, headers, _ = bench_mocks["completion_calls"][0]
        assert "Authorization" not in headers

    def test_api_key_added_to_authorization_header(self, monkeypatch, bench_mocks):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-secret")
        run_benchmark(make_args())

        _, headers, _ = bench_mocks["completion_calls"][0]
        assert headers["Authorization"] == "Bearer sk-secret"


class TestRunBenchmarkRequest:
    def test_payload_fields_and_url(self, monkeypatch, bench_mocks):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "")
        args = make_args(
            base_url="http://srv:8888/",  # trailing slash must be stripped
            model="test-model",
            reasoning_effort="high",
            max_tokens=512,
        )
        run_benchmark(args)

        url, headers, payload = bench_mocks["completion_calls"][0]
        assert url == "http://srv:8888/v1/chat/completions"
        assert payload["model"] == "test-model"
        assert payload["reasoning_effort"] == "high"
        assert payload["max_tokens"] == 512
        assert payload["temperature"] == 0.0
        assert len(payload["messages"]) == 1
        assert "HAYSTACK BODY TEXT" in payload["messages"][0]["content"]

    def test_model_and_effort_omitted_when_not_set(self, monkeypatch, bench_mocks):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "")
        run_benchmark(make_args())

        _, _, payload = bench_mocks["completion_calls"][0]
        assert "model" not in payload
        assert "reasoning_effort" not in payload

    def test_haystack_generation_arguments(self, monkeypatch, bench_mocks, tmp_path):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "")
        run_benchmark(make_args(tokens=4096, token_ratio=0.5))

        assert bench_mocks["haystack_calls"] == [(4096, 0.5, None)]

    def test_request_exception_reports_and_skips_save(
        self, monkeypatch, bench_mocks, tmp_path, capsys
    ):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")

        def boom(url, headers, payload, metrics):
            raise requests.exceptions.ConnectionError("connection refused")

        monkeypatch.setattr(benchmark, "execute_chat_completion", boom)

        # Must return normally (no exception, no report saved).
        run_benchmark(make_args(output=str(tmp_path / "r.json")))

        err = capsys.readouterr().err
        assert "Request failed" in err
        assert "connection refused" in err
        assert bench_mocks["save_report_calls"] == []


class TestRunBenchmarkResults:
    def test_needle_verification_pass_and_fail(self, monkeypatch, bench_mocks, capsys):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")
        run_benchmark(make_args())

        out = capsys.readouterr().out
        assert "[PASS] ALPHA (start, 2%): ALPHA-111111" in out
        assert "[PASS] GAMMA (mid-2, 65%): GAMMA-333333" in out
        assert "[FAIL] BETA (mid-1, 35%): expected BETA-222222" in out
        assert "[FAIL] DELTA (end, 95%): expected DELTA-444444" in out
        assert "Score: 2/4" in out

    def test_finish_reason_length_warns(self, monkeypatch, bench_mocks, capsys):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")
        monkeypatch.setattr(
            benchmark,
            "execute_chat_completion",
            lambda url, headers, payload, metrics: make_completion_data(
                finish_reason="length"
            ),
        )
        run_benchmark(make_args(max_tokens=64))

        out = capsys.readouterr().out
        assert "WARNING" in out
        assert "max_tokens" in out

    def test_output_report_structure(self, monkeypatch, bench_mocks, tmp_path, capsys):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")
        out_path = str(tmp_path / "report.json")
        run_benchmark(
            make_args(
                output=out_path,
                model="server-model",
                reasoning_effort="medium",
                tokens=2048,
            )
        )

        assert len(bench_mocks["save_report_calls"]) == 1
        path, report = bench_mocks["save_report_calls"][0]
        assert path == out_path
        assert report["model"] == "server-model"
        assert report["reasoning_effort"] == "medium"
        assert report["target_tokens"] == 2048
        assert report["prompt_tokens"] == 5000
        assert report["completion_tokens"] == 64
        assert report["reasoning_tokens"] == 16
        assert report["finish_reason"] == "stop"
        assert report["score"] == "2/4"
        assert report["passed_count"] == 2
        assert report["total_needles"] == 4
        assert report["haystack_source"] == "synthetic_logs"
        assert "timestamp" in report
        # vram is None because query_vram_snapshot returned None.
        assert report["vram"] is None
        # Needles detail present.
        assert report["needles"]["ALPHA (start, 2%)"] == {
            "expected": "ALPHA-111111",
            "found": True,
        }

    def test_report_model_defaults_to_server_default(
        self, monkeypatch, bench_mocks, tmp_path
    ):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "")
        run_benchmark(make_args(output=str(tmp_path / "r.json")))

        _, report = bench_mocks["save_report_calls"][0]
        assert report["model"] == "server_default"
        assert report["haystack_source"] == "synthetic_logs"

    def test_vram_report_computed_when_baseline_present(
        self, monkeypatch, bench_mocks, tmp_path
    ):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")
        monkeypatch.setattr(
            benchmark,
            "query_vram_snapshot",
            lambda gpu_id: {
                "gpu_id": 0,
                "used_mb": 1000.0,
                "total_mb": 8000.0,
                "free_mb": 7000.0,
                "utilization_pct": 12.5,
            },
        )
        run_benchmark(make_args(output=str(tmp_path / "r.json")))

        _, report = bench_mocks["save_report_calls"][0]
        vram = report["vram"]
        assert vram is not None
        assert vram["baseline_used_mb"] == 1000.0
        # Baseline seeds metrics.peak; no higher sample -> peak == baseline.
        assert vram["peak_used_mb"] == 1000.0
        assert vram["delta_mb"] == 0.0
        assert vram["total_mb"] == 8000.0
        assert vram["peak_utilization_pct"] == 12.5

    def test_verbose_prints_reasoning_trace(self, monkeypatch, bench_mocks, capsys):
        monkeypatch.setattr(benchmark, "get_api_key", lambda: "sk-test")
        monkeypatch.setattr(
            benchmark,
            "execute_chat_completion",
            lambda url, headers, payload, metrics: {
                "choices": [
                    {
                        "message": {
                            "content": "answer",
                            "reasoning_content": "long thought process",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {},
                "timings": {},
            },
        )
        run_benchmark(make_args(verbose=True))
        out = capsys.readouterr().out
        assert "long thought process" in out

        capsys.readouterr()
        run_benchmark(make_args(verbose=False))
        out = capsys.readouterr().out
        assert "long thought process" not in out
        assert "hidden" in out