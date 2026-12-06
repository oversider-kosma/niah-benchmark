"""Unit tests for niah_benchmark.cli (parse_args and main dispatch)."""

import sys
import tomllib
from pathlib import Path

import pytest

from niah_benchmark import cli
from niah_benchmark.cli import main, parse_args
from niah_benchmark.defaults import (
    DEFAULT_BASE_URL,
    DEFAULT_TOKEN_RATIO,
    DEFAULT_TOKENS,
    LOG_GLOB,
)


def _pyproject_version() -> str:
    """project.version from the repo's pyproject.toml, so the -V assertion
    stays valid across version bumps (no hardcoded value)."""
    path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    with open(path, "rb") as f:
        return tomllib.load(f)["project"]["version"]


# ---------------------------------------------------------------------------
# parse_args
# ---------------------------------------------------------------------------


class TestParseArgs:
    def test_defaults(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["niah-benchmark"])
        args = parse_args()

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

    def test_all_flags(self, monkeypatch):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "niah-benchmark",
                "-t", "4096",
                "--token-ratio", "0.5",
                "-m", "my-model",
                "-u", "http://example.com:1234",
                "--max-tokens", "128",
                "--gpu-id", "2",
                "--log-glob", "/var/log/*.log",
                "-v",
                "--reasoning-effort", "high",
                "--haystack-file", "book.txt",
                "-o", "out.json",
                "-s",
                "-l",
            ],
        )
        args = parse_args()

        assert args.tokens == 4096
        assert args.token_ratio == 0.5
        assert args.model == "my-model"
        assert args.base_url == "http://example.com:1234"
        assert args.max_tokens == 128
        assert args.gpu_id == 2
        assert args.log_glob == "/var/log/*.log"
        assert args.verbose is True
        assert args.reasoning_effort == "high"
        assert args.haystack_file == "book.txt"
        assert args.output == "out.json"
        assert args.silent is True
        assert args.list_models is True

    def test_long_flags_equivalent(self, monkeypatch):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "niah-benchmark",
                "--tokens", "10",
                "--model", "m",
                "--base-url", "http://x",
                "--max-tokens", "5",
                "--output", "o.json",
                "--silent",
                "--verbose",
                "--list-models",
            ],
        )
        args = parse_args()
        assert (args.tokens, args.model, args.base_url) == (10, "m", "http://x")
        assert args.max_tokens == 5
        assert args.output == "o.json"
        assert args.silent and args.verbose and args.list_models

    @pytest.mark.parametrize("effort", ["low", "medium", "high"])
    def test_valid_reasoning_efforts(self, monkeypatch, effort):
        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "--reasoning-effort", effort])
        assert parse_args().reasoning_effort == effort

    def test_invalid_reasoning_effort_exits_2(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "--reasoning-effort", "ultra"])
        with pytest.raises(SystemExit) as excinfo:
            parse_args()
        assert excinfo.value.code == 2
        assert "invalid choice" in capsys.readouterr().err

    def test_invalid_int_exits_2(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "-t", "abc"])
        with pytest.raises(SystemExit) as excinfo:
            parse_args()
        assert excinfo.value.code == 2

    def test_version_flag_exits_0(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "-V"])
        with pytest.raises(SystemExit) as excinfo:
            parse_args()
        assert excinfo.value.code == 0
        out = capsys.readouterr().out
        assert _pyproject_version() in out

    def test_help_exits_0(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "--help"])
        with pytest.raises(SystemExit) as excinfo:
            parse_args()
        assert excinfo.value.code == 0
        assert "Multi-Needle-In-A-Haystack" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# main dispatch
# ---------------------------------------------------------------------------


@pytest.fixture
def dispatch_mocks(monkeypatch):
    """Patch all dispatch targets in the cli module namespace."""
    calls = []

    monkeypatch.setattr(
        cli,
        "render_report_table",
        lambda path: calls.append(("table", path)),
    )
    monkeypatch.setattr(
        cli,
        "render_report_csv",
        lambda path: calls.append(("csv", path)),
    )
    monkeypatch.setattr(
        cli,
        "list_available_models",
        lambda base_url: calls.append(("models", base_url)),
    )
    monkeypatch.setattr(
        cli,
        "run_benchmark",
        lambda args: calls.append(("benchmark", args)),
    )
    return calls


class TestMainDispatch:
    def test_read_report_table(self, monkeypatch, dispatch_mocks):
        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "-r", "report.json"])
        main()
        assert dispatch_mocks == [("table", "report.json")]

    def test_read_report_to_csv(self, monkeypatch, dispatch_mocks):
        monkeypatch.setattr(
            sys, "argv", ["niah-benchmark", "--read-report-to-csv", "r.json"]
        )
        main()
        assert dispatch_mocks == [("csv", "r.json")]

    def test_list_models(self, monkeypatch, dispatch_mocks):
        monkeypatch.setattr(
            sys, "argv", ["niah-benchmark", "-l", "-u", "http://srv:1"]
        )
        main()
        assert dispatch_mocks == [("models", "http://srv:1")]

    def test_list_models_uses_default_base_url(self, monkeypatch, dispatch_mocks):
        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "-l"])
        main()
        assert dispatch_mocks == [("models", DEFAULT_BASE_URL)]

    def test_benchmark_dispatch(self, monkeypatch, dispatch_mocks):
        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "-t", "512"])
        main()
        assert len(dispatch_mocks) == 1
        kind, args = dispatch_mocks[0]
        assert kind == "benchmark"
        assert args.tokens == 512

    def test_read_report_takes_precedence(self, monkeypatch, dispatch_mocks):
        monkeypatch.setattr(
            sys,
            "argv",
            ["niah-benchmark", "-r", "a.json", "--read-report-to-csv", "b.json", "-l"],
        )
        main()
        assert dispatch_mocks == [("table", "a.json")]

    def test_silent_redirects_stdout(self, monkeypatch, capsys):
        noisy_calls = []

        def noisy_benchmark(args):
            noisy_calls.append(args)
            print("this should be silenced")

        monkeypatch.setattr(cli, "run_benchmark", noisy_benchmark)
        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "-s"])
        main()

        assert len(noisy_calls) == 1
        assert "this should be silenced" not in capsys.readouterr().out

    def test_non_silent_keeps_stdout(self, monkeypatch, capsys):
        def noisy_benchmark(args):
            print("visible output")

        monkeypatch.setattr(cli, "run_benchmark", noisy_benchmark)
        monkeypatch.setattr(sys, "argv", ["niah-benchmark"])
        main()
        assert "visible output" in capsys.readouterr().out

    def test_keyboard_interrupt_exits_130(self, monkeypatch, capsys):
        def interrupt(args):
            raise KeyboardInterrupt

        monkeypatch.setattr(cli, "run_benchmark", interrupt)
        monkeypatch.setattr(sys, "argv", ["niah-benchmark"])

        with pytest.raises(SystemExit) as excinfo:
            main()
        assert excinfo.value.code == 130
        assert "interrupted" in capsys.readouterr().err

    def test_keyboard_interrupt_silent_exits_130_without_message(
        self, monkeypatch, capsys
    ):
        def interrupt(args):
            raise KeyboardInterrupt

        monkeypatch.setattr(cli, "run_benchmark", interrupt)
        monkeypatch.setattr(sys, "argv", ["niah-benchmark", "-s"])

        with pytest.raises(SystemExit) as excinfo:
            main()
        assert excinfo.value.code == 130
        assert "interrupted" not in capsys.readouterr().err