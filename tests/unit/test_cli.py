"""Unit tests for niah_benchmark.cli and niah_benchmark.console_ui."""

import sys
import types
from pathlib import Path

import pytest
import tomllib
from niah_benchmark.cli import build_config_from_args, main, parse_args
from niah_benchmark.console_ui import ConsolePresenter, print_models_list
from niah_benchmark.defaults import (
    DEFAULT_BASE_URL,
    DEFAULT_TOKEN_RATIO,
    DEFAULT_TOKENS,
    LOG_GLOB,
)
from niah_benchmark.events import (
    BenchmarkStartedEvent,
    HaystackGeneratingEvent,
    LogMessageEvent,
    ProgressTickEvent,
    StreamDeltaEvent,
)
from niah_benchmark.models import (
    BenchmarkConfig,
    BenchmarkResult,
    ModelInfo,
    ServerConnectionError,
)

from niah_benchmark import cli


def _pyproject_version() -> str:
    path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    with open(path, "rb") as f:
        return tomllib.load(f)["project"]["version"]


class TestParseArgs:
    def test_defaults(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["niah-benchmark"])
        args = parse_args()

        assert args.gui is False
        assert args.tokens == DEFAULT_TOKENS == 8192
        assert args.token_ratio == DEFAULT_TOKEN_RATIO == 0.8
        assert args.base_url == DEFAULT_BASE_URL == "http://localhost:8888"
        assert args.max_tokens == 2048
        assert args.gpu_id == 0
        assert args.log_glob == LOG_GLOB
        assert args.model is None
        assert args.verbose is False
        assert args.silent is False
        assert args.reasoning_effort is None
        assert args.haystack_file is None
        assert args.output is None
        assert args.read_report is None
        assert args.read_report_to_csv is None
        assert args.list_models is False

    def test_all_flags_and_config_mapping(self, monkeypatch):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "niah-benchmark",
                "-g",
                "-t",
                "4096",
                "--token-ratio",
                "0.5",
                "-m",
                "my-model",
                "-u",
                "http://example.com:1234",
                "--max-tokens",
                "128",
                "--gpu-id",
                "2",
                "--log-glob",
                "/var/log/*.log",
                "-v",
                "--reasoning-effort",
                "high",
                "--haystack-file",
                "book.txt",
                "-o",
                "out.json",
                "-s",
                "-l",
            ],
        )
        args = parse_args()
        assert args.gui is True
        assert args.verbose is True
        assert args.silent is True
        assert args.list_models is True

        cfg = build_config_from_args(args)
        assert cfg == BenchmarkConfig(
            target_tokens=4096,
            token_ratio=0.5,
            model="my-model",
            base_url="http://example.com:1234",
            max_tokens=128,
            reasoning_effort="high",
            haystack_file="book.txt",
            gpu_id=2,
            log_glob="/var/log/*.log",
            output_path="out.json",
        )

    def test_invalid_reasoning_effort_exits_2(self, monkeypatch, capsys):
        monkeypatch.setattr(
            sys, "argv", ["niah-benchmark", "--reasoning-effort", "ultra"]
        )
        with pytest.raises(SystemExit) as excinfo:
            parse_args()
        assert excinfo.value.code == 2
        assert "invalid choice" in capsys.readouterr().err

    def test_version_flag_exits_0(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "-V"])
        with pytest.raises(SystemExit) as excinfo:
            parse_args()
        assert excinfo.value.code == 0
        assert _pyproject_version() in capsys.readouterr().out


@pytest.fixture
def dispatch_mocks(monkeypatch):
    calls = []

    monkeypatch.setattr(
        cli,
        "load_report_records",
        lambda path: calls.append(("load", path)) or [{"model": "m1", "score": "4/4"}],
    )
    monkeypatch.setattr(
        cli,
        "format_report_table",
        lambda records, source_label="": (
            calls.append(("table", source_label)) or "TABLE"
        ),
    )
    monkeypatch.setattr(
        cli,
        "format_report_csv",
        lambda records: calls.append(("csv", len(records))) or "run,model\n1,m1\n",
    )
    monkeypatch.setattr(
        cli,
        "list_available_models",
        lambda base_url: (
            calls.append(("models", base_url))
            or [ModelInfo(id="m1", context_length=4096)]
        ),
    )
    monkeypatch.setattr(
        cli,
        "run_benchmark",
        lambda config, on_event=None: (
            calls.append(("benchmark", config, on_event))
            or BenchmarkResult(
                report={
                    "elapsed_sec": 1.0,
                    "score": "4/4",
                    "needles": {},
                    "answer": "ok",
                }
            )
        ),
    )
    return calls


class TestMainDispatch:
    def test_gui_flag_launches_gui_with_initial_config(self, monkeypatch):
        gui_calls = []
        fake_app_mod = types.ModuleType("niah_benchmark.gui.app")
        fake_app_mod.launch_gui = lambda initial_config: gui_calls.append(
            initial_config
        )
        monkeypatch.setitem(sys.modules, "niah_benchmark.gui.app", fake_app_mod)

        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "--gui", "-t", "2048"])
        main()

        assert len(gui_calls) == 1
        assert gui_calls[0].target_tokens == 2048

    def test_no_console_auto_launches_gui(self, monkeypatch):
        gui_calls = []
        fake_app_mod = types.ModuleType("niah_benchmark.gui.app")
        fake_app_mod.launch_gui = lambda initial_config: gui_calls.append(
            initial_config
        )
        monkeypatch.setitem(sys.modules, "niah_benchmark.gui.app", fake_app_mod)

        monkeypatch.setattr(sys, "stdout", None)
        monkeypatch.setattr(sys, "stderr", None)
        monkeypatch.setattr(sys, "argv", ["niah-benchmark"])

        main()
        assert len(gui_calls) == 1

    def test_read_report_table(self, monkeypatch, dispatch_mocks, capsys):
        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "-r", "report.json"])
        main()
        assert dispatch_mocks == [("load", "report.json"), ("table", "report.json")]
        assert "TABLE" in capsys.readouterr().out

    def test_read_report_to_csv(self, monkeypatch, dispatch_mocks, capsys):
        monkeypatch.setattr(
            sys, "argv", ["niah-benchmark", "--read-report-to-csv", "r.json"]
        )
        main()
        assert dispatch_mocks == [("load", "r.json"), ("csv", 1)]
        assert "run,model" in capsys.readouterr().out

    def test_list_models(self, monkeypatch, dispatch_mocks, capsys):
        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "-l", "-u", "http://srv:1"])
        main()
        assert dispatch_mocks == [("models", "http://srv:1")]
        out = capsys.readouterr().out
        assert "m1" in out and "4,096" in out

    def test_silent_passes_no_event_handler_and_suppresses_output(
        self, monkeypatch, dispatch_mocks, capsys
    ):
        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "-s"])
        main()
        kind, _, on_event = dispatch_mocks[0]
        assert kind == "benchmark"
        assert on_event is None
        assert capsys.readouterr().out == ""

    def test_benchmark_error_exits_1(self, monkeypatch, capsys):
        def fail(*args, **kwargs):
            raise ServerConnectionError("server down")

        monkeypatch.setattr(cli, "run_benchmark", fail)
        monkeypatch.setattr(sys, "argv", ["niah-benchmark"])

        with pytest.raises(SystemExit) as excinfo:
            main()
        assert excinfo.value.code == 1
        assert "[ERROR] server down" in capsys.readouterr().err

    def test_keyboard_interrupt_exits_130(self, monkeypatch, capsys):
        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt

        monkeypatch.setattr(cli, "run_benchmark", interrupt)
        monkeypatch.setattr(sys, "argv", ["niah-benchmark"])

        with pytest.raises(SystemExit) as excinfo:
            main()
        assert excinfo.value.code == 130
        assert "interrupted" in capsys.readouterr().err


class TestConsolePresenter:
    def test_renders_events_and_verbose_reasoning(self, capsys):
        presenter = ConsolePresenter(verbose=True)
        presenter.handle_event(LogMessageEvent(level="warning", message="no key"))
        presenter.handle_event(
            HaystackGeneratingEvent(target_tokens=100, total_words=80, token_ratio=0.8)
        )
        presenter.handle_event(
            BenchmarkStartedEvent(
                model="m1",
                reasoning_effort="low",
                api_url="http://localhost:8888/v1/chat/completions",
                prompt_chars=500,
                secrets={"ALPHA (start, 2%)": "ALPHA-123456"},
                baseline_vram={
                    "gpu_id": 0,
                    "used_mb": 1024.0,
                    "total_mb": 8192.0,
                    "utilization_pct": 12.5,
                },
            )
        )
        presenter.handle_event(
            ProgressTickEvent(
                phase="prefill_progress",
                elapsed_sec=1.0,
                total_tokens_est=100,
                progress_pct=0.5,
                n_tokens=50,
                prefill_tps=50.0,
                eta_sec=1.0,
            )
        )
        presenter.handle_event(StreamDeltaEvent(content_delta="ignored"))

        result = BenchmarkResult(
            report={
                "elapsed_sec": 2.5,
                "ttft_sec": 1.0,
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "reasoning_tokens": 5,
                "prefill_tps": 100.0,
                "generation_tps": 10.0,
                "vram": {
                    "peak_used_mb": 2048.0,
                    "total_mb": 8192.0,
                    "peak_utilization_pct": 25.0,
                    "delta_mb": 1024.0,
                },
                "reasoning": "step by step",
                "answer": "ALPHA-123456",
                "needles": {
                    "ALPHA (start, 2%)": {"expected": "ALPHA-123456", "found": True}
                },
                "score": "1/1",
            },
            warnings=["Peak VRAM exceeded 95%"],
            saved_total_runs=3,
        )
        presenter.print_result(result, output_path="out.json")

        out = capsys.readouterr().out
        assert "[!] no key" in out
        assert "ALPHA-123456" in out
        assert "step by step" in out
        assert "[PASS] ALPHA (start, 2%): ALPHA-123456" in out
        assert "total runs in file: 3" in out

    def test_print_models_list_empty_and_populated(self, capsys):
        print_models_list("http://srv", [])
        assert "empty model list" in capsys.readouterr().out

        print_models_list("http://srv", [ModelInfo(id="solo")])
        assert "• solo" in capsys.readouterr().out
