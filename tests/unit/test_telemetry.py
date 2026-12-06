"""Unit tests for niah_benchmark.telemetry."""

import threading
import time

import pytest

from niah_benchmark import telemetry
from niah_benchmark.telemetry import (
    PROGRESS_RE,
    TASK_TOKENS_RE,
    BenchmarkMetrics,
    compute_speeds,
    monitor_progress_and_logs,
    monitor_vram_peak,
    query_vram_snapshot,
)

MB = 1024**2


# ---------------------------------------------------------------------------
# Regexes
# ---------------------------------------------------------------------------


class TestRegexes:
    def test_task_tokens_re(self):
        assert TASK_TOKENS_RE.search("task.n_tokens = 1234").group(1) == "1234"
        assert TASK_TOKENS_RE.search("task.n_tokens=0").group(1) == "0"
        assert (
            TASK_TOKENS_RE.search(
                "srv  log_server_response: done, task.n_tokens =  96 , other"
            ).group(1)
            == "96"
        )
        assert TASK_TOKENS_RE.search("nothing here") is None

    def test_progress_re_plain(self):
        m = PROGRESS_RE.search(
            "srv  decode: prompt processing, n_tokens = 512, progress = 0.5000"
        )
        assert m is not None
        assert m.group(1) == "512"
        assert m.group(2) == "0.5000"
        assert m.group(3) is None

    def test_progress_re_with_tps(self):
        m = PROGRESS_RE.search(
            "prompt processing, n_tokens = 1024, progress = 0.7500 "
            "(avg 300.0/ 300.00 tokens per second)"
        )
        assert m is not None
        assert m.group(1) == "1024"
        assert m.group(2) == "0.7500"
        assert m.group(3) == "300.00"

    def test_progress_re_tight_spacing(self):
        m = PROGRESS_RE.search("prompt processing, n_tokens=64, progress=0.25")
        assert m is not None
        assert m.group(1) == "64"
        assert m.group(2) == "0.25"

    def test_progress_re_no_match(self):
        assert PROGRESS_RE.search("generation completed") is None


# ---------------------------------------------------------------------------
# compute_speeds
# ---------------------------------------------------------------------------


class TestComputeSpeeds:
    def test_timings_passthrough(self):
        data = {
            "timings": {"prompt_per_second": 100.0, "predicted_per_second": 50.0},
            "usage": {"prompt_tokens": 100, "completion_tokens": 10},
        }
        metrics = BenchmarkMetrics(start_time=100.0, first_token_time=102.0)
        prompt_tps, gen_tps, ttft = compute_speeds(data, metrics, end_time=112.0)
        assert prompt_tps == 100.0
        assert gen_tps == 50.0
        assert ttft == 2.0

    def test_prompt_tps_fallback_to_ttft(self):
        data = {"usage": {"prompt_tokens": 1000, "completion_tokens": 50}}
        metrics = BenchmarkMetrics(start_time=100.0, first_token_time=102.0)
        prompt_tps, gen_tps, ttft = compute_speeds(data, metrics, end_time=112.0)
        assert ttft == 2.0
        assert prompt_tps == pytest.approx(500.0)  # 1000 / 2.0
        assert gen_tps == pytest.approx(5.0)  # 50 / (112 - 102)

    def test_prompt_tps_fallback_to_logged_tps(self):
        data = {"usage": {}}
        metrics = BenchmarkMetrics(
            start_time=100.0, last_logged_prefill_tps=42.0
        )
        prompt_tps, gen_tps, ttft = compute_speeds(data, metrics, end_time=110.0)
        assert prompt_tps == 42.0
        assert ttft is None
        assert gen_tps is None

    def test_no_data_at_all(self):
        metrics = BenchmarkMetrics(start_time=100.0)
        prompt_tps, gen_tps, ttft = compute_speeds({}, metrics, end_time=101.0)
        assert (prompt_tps, gen_tps, ttft) == (None, None, None)

    def test_prefill_end_used_as_boundary(self):
        data = {"usage": {"prompt_tokens": 500, "completion_tokens": 20}}
        metrics = BenchmarkMetrics(
            start_time=100.0, prefill_end_time=101.0
        )
        prompt_tps, gen_tps, ttft = compute_speeds(data, metrics, end_time=106.0)
        assert ttft == 1.0
        assert prompt_tps == pytest.approx(500.0)
        assert gen_tps == pytest.approx(4.0)  # 20 / (106 - 101)

    def test_gen_tps_guard_when_end_before_boundary(self):
        data = {"usage": {"prompt_tokens": 10, "completion_tokens": 10}}
        metrics = BenchmarkMetrics(start_time=100.0, first_token_time=110.0)
        prompt_tps, gen_tps, ttft = compute_speeds(data, metrics, end_time=105.0)
        assert ttft == 10.0
        assert gen_tps is None

    def test_first_token_time_zero_not_treated_as_boundary(self):
        # boundary_time must be truthy AND > start_time.
        metrics = BenchmarkMetrics(start_time=0.0, first_token_time=0.0)
        prompt_tps, gen_tps, ttft = compute_speeds({}, metrics, end_time=1.0)
        assert ttft is None


# ---------------------------------------------------------------------------
# pynvml fakes
# ---------------------------------------------------------------------------


class _MemInfo:
    def __init__(self, used, total, free):
        self.used = used
        self.total = total
        self.free = free


class FakePynvml:
    """Stand-in for the pynvml module."""

    class NVMLError(Exception):
        pass

    def __init__(self, mem_infos=None, init_error=None, info_error=None):
        self._mem_infos = mem_infos or []
        self._init_error = init_error
        self._info_error = info_error
        self.init_calls = 0
        self.shutdown_calls = 0
        self.handle_requests = []

    def nvmlInit(self):
        self.init_calls += 1
        if self._init_error:
            raise self._init_error

    def nvmlDeviceGetHandleByIndex(self, idx):
        self.handle_requests.append(idx)
        return f"handle-{idx}"

    def nvmlDeviceGetMemoryInfo(self, handle):
        if self._info_error:
            raise self._info_error
        if self._mem_infos:
            return self._mem_infos.pop(0)
        return _MemInfo(0, 0, 0)

    def nvmlShutdown(self):
        self.shutdown_calls += 1


class FakeStopEvent:
    """Event whose wait() sets the flag after N calls (no real sleeping)."""

    def __init__(self, set_after=1):
        self._set = False
        self._set_after = set_after
        self.wait_calls = 0

    def is_set(self):
        return self._set

    def set(self):
        self._set = True

    def wait(self, timeout=None):
        self.wait_calls += 1
        if self.wait_calls >= self._set_after:
            self._set = True
        return True


# ---------------------------------------------------------------------------
# query_vram_snapshot
# ---------------------------------------------------------------------------


class TestQueryVramSnapshot:
    def test_returns_none_without_pynvml(self, monkeypatch):
        monkeypatch.setattr(telemetry, "HAS_PYNVML", False)
        assert query_vram_snapshot(0) is None

    def test_converts_bytes_to_mb(self, monkeypatch):
        fake = FakePynvml(
            mem_infos=[_MemInfo(used=2 * 1024**3, total=8 * 1024**3, free=6 * 1024**3)]
        )
        monkeypatch.setattr(telemetry, "HAS_PYNVML", True)
        monkeypatch.setattr(telemetry, "pynvml", fake)

        snap = query_vram_snapshot(3)

        assert snap == {
            "gpu_id": 3,
            "used_mb": 2048.0,
            "total_mb": 8192.0,
            "free_mb": 6144.0,
            "utilization_pct": 25.0,
        }
        assert fake.handle_requests == [3]
        assert fake.init_calls == 1
        assert fake.shutdown_calls == 1  # finally block always shuts down

    def test_nvml_error_returns_none(self, monkeypatch):
        fake = FakePynvml(init_error=FakePynvml.NVMLError("no device"))
        monkeypatch.setattr(telemetry, "HAS_PYNVML", True)
        monkeypatch.setattr(telemetry, "pynvml", fake)

        assert query_vram_snapshot(0) is None
        assert fake.shutdown_calls == 1

    def test_memory_info_error_returns_none(self, monkeypatch):
        fake = FakePynvml(info_error=FakePynvml.NVMLError("query failed"))
        monkeypatch.setattr(telemetry, "HAS_PYNVML", True)
        monkeypatch.setattr(telemetry, "pynvml", fake)

        assert query_vram_snapshot(0) is None

    def test_zero_total_gives_zero_utilization(self, monkeypatch):
        fake = FakePynvml(mem_infos=[_MemInfo(used=0, total=0, free=0)])
        monkeypatch.setattr(telemetry, "HAS_PYNVML", True)
        monkeypatch.setattr(telemetry, "pynvml", fake)

        snap = query_vram_snapshot(0)
        assert snap["utilization_pct"] == 0.0


# ---------------------------------------------------------------------------
# monitor_vram_peak
# ---------------------------------------------------------------------------


class TestMonitorVramPeak:
    def test_returns_immediately_without_pynvml(self, monkeypatch):
        monkeypatch.setattr(telemetry, "HAS_PYNVML", False)
        metrics = BenchmarkMetrics(start_time=0.0)
        # An unset event would hang forever if the function misbehaved.
        monitor_vram_peak(threading.Event(), 0, metrics)
        assert metrics.peak_vram_used_mb is None

    def test_records_peak_and_shuts_down(self, monkeypatch):
        fake = FakePynvml(
            mem_infos=[
                _MemInfo(used=3000 * MB, total=8 * 1024**3, free=0),
                _MemInfo(used=1000 * MB, total=8 * 1024**3, free=0),
            ]
        )
        monkeypatch.setattr(telemetry, "HAS_PYNVML", True)
        monkeypatch.setattr(telemetry, "pynvml", fake)

        metrics = BenchmarkMetrics(start_time=0.0)
        stop_event = FakeStopEvent(set_after=1)  # exit after first poll

        monitor_vram_peak(stop_event, 0, metrics)

        assert metrics.peak_vram_used_mb == 3000.0
        assert stop_event.wait_calls == 1
        assert fake.shutdown_calls == 1

    def test_peak_only_grows(self, monkeypatch):
        fake = FakePynvml(
            mem_infos=[
                _MemInfo(used=1000 * MB, total=8 * 1024**3, free=0),
                _MemInfo(used=2500 * MB, total=8 * 1024**3, free=0),
                _MemInfo(used=500 * MB, total=8 * 1024**3, free=0),
            ]
        )
        monkeypatch.setattr(telemetry, "HAS_PYNVML", True)
        monkeypatch.setattr(telemetry, "pynvml", fake)

        metrics = BenchmarkMetrics(start_time=0.0)
        monitor_vram_peak(FakeStopEvent(set_after=2), 0, metrics)

        assert metrics.peak_vram_used_mb == 2500.0

    def test_init_error_is_suppressed(self, monkeypatch):
        fake = FakePynvml(init_error=FakePynvml.NVMLError("boom"))
        monkeypatch.setattr(telemetry, "HAS_PYNVML", True)
        monkeypatch.setattr(telemetry, "pynvml", fake)

        metrics = BenchmarkMetrics(start_time=0.0)
        monitor_vram_peak(threading.Event(), 0, metrics)  # must not raise
        assert metrics.peak_vram_used_mb is None


# ---------------------------------------------------------------------------
# monitor_progress_and_logs
# ---------------------------------------------------------------------------


LOG_LINES = [
    "some unrelated noise line",
    "task.n_tokens = 4096",
    "prompt processing, n_tokens = 1024, progress = 0.2500",
    "prompt processing, n_tokens = 2048, progress = 0.5000 (x/ 512.00 tokens per second)",
    "prompt processing, n_tokens = 4096, progress = 1.0000 (x/ 512.00 tokens per second)",
]


class TestMonitorProgressAndLogs:
    def _run(self, monkeypatch, tmp_path, stop_event, fake_sleep, metrics=None):
        monkeypatch.setattr(time, "time", lambda: 1000.0)
        monkeypatch.setattr(time, "sleep", fake_sleep)
        if metrics is None:
            metrics = BenchmarkMetrics(start_time=999.0)
        monitor_progress_and_logs(
            stop_event,
            est_total_tokens=9999,
            metrics=metrics,
            log_glob=str(tmp_path / "*.log"),
        )
        return metrics

    def test_parses_log_lines_and_updates_metrics(self, monkeypatch, tmp_path, capsys):
        log_path = tmp_path / "server.log"
        log_path.write_text("")  # exists but empty; content appended during run

        stop_event = threading.Event()
        sleep_calls = []

        def fake_sleep(_timeout):
            sleep_calls.append(_timeout)
            if len(sleep_calls) == 1:
                # Initial attach seeks to END; append content afterwards.
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write("\n".join(LOG_LINES) + "\n")
            else:
                stop_event.set()

        metrics = self._run(monkeypatch, tmp_path, stop_event, fake_sleep)

        assert stop_event.is_set()
        assert len(sleep_calls) == 2
        assert metrics.log_total_tokens == 4096
        assert metrics.log_n_tokens == 4096
        assert metrics.log_progress == 1.0
        assert metrics.last_logged_prefill_tps == 512.0
        assert metrics.prefill_end_time == 1000.0

        out = capsys.readouterr().out
        assert "Monitoring server log" in out

    def test_no_logs_available(self, monkeypatch, tmp_path, capsys):
        stop_event = threading.Event()

        def fake_sleep(_timeout):
            stop_event.set()

        metrics = self._run(monkeypatch, tmp_path, stop_event, fake_sleep)

        assert stop_event.is_set()
        assert metrics.log_progress is None
        assert "Prefilling prompt" in capsys.readouterr().out

    def test_switches_to_newer_log_file(self, monkeypatch, tmp_path, capsys):
        import os

        log1 = tmp_path / "old.log"
        log1.write_text("")

        stop_event = threading.Event()
        sleep_calls = []

        def fake_sleep(_timeout):
            sleep_calls.append(_timeout)
            if len(sleep_calls) == 1:
                # A newer log file appears mid-run; it is read from the start.
                log2 = tmp_path / "new.log"
                log2.write_text(
                    "prompt processing, n_tokens = 100, progress = 0.1000 "
                    "(x/ 100.00 tokens per second)\n"
                )
                os.utime(log1, (990.0, 990.0))
                os.utime(log2, (1000.0, 1000.0))
            else:
                stop_event.set()

        metrics = self._run(monkeypatch, tmp_path, stop_event, fake_sleep)

        assert stop_event.is_set()
        out = capsys.readouterr().out
        assert "Switched to new" in out
        # new.log parsed from the start; total tokens estimated from progress
        # (100 / 0.1 = 1000) since old.log content was never read.
        assert metrics.log_n_tokens == 100
        assert metrics.log_progress == 0.1
        assert metrics.log_total_tokens == 1000
        assert metrics.last_logged_prefill_tps == 100.0