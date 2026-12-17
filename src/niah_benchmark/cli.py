import argparse
import os
import sys
from contextlib import suppress

from niah_benchmark.benchmark import run_benchmark
from niah_benchmark.client import list_available_models
from niah_benchmark.console_ui import ConsolePresenter, print_models_list
from niah_benchmark.defaults import (
    DEFAULT_BASE_URL,
    DEFAULT_TOKEN_RATIO,
    DEFAULT_TOKENS,
    LOG_GLOB,
)
from niah_benchmark.models import BenchmarkConfig, BenchmarkError
from niah_benchmark.reporting import (
    format_report_csv,
    format_report_table,
    load_report_records,
)
from niah_benchmark.utils import get_version


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a Multi-Needle-In-A-Haystack (NIAH) retrieval benchmark.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-g",
        "--gui",
        action="store_true",
        help="Launch the graphical user interface.",
    )
    parser.add_argument(
        "-t",
        "--tokens",
        type=int,
        default=DEFAULT_TOKENS,
        help="Target haystack size in tokens.",
    )
    parser.add_argument(
        "--token-ratio",
        type=float,
        default=DEFAULT_TOKEN_RATIO,
        help="Words-to-target-tokens multiplier used to estimate haystack length (0.8 ~= 1.25 tok/word).",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=None,
        help="Model identifier (omitted from payload if not specified).",
    )
    parser.add_argument(
        "-u",
        "--base-url",
        type=str,
        default=DEFAULT_BASE_URL,
        help="Base URL of the OpenAI-compatible server.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Maximum tokens to generate (increase for reasoning models).",
    )
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="GPU index for VRAM utilization reporting.",
    )
    parser.add_argument(
        "--log-glob",
        type=str,
        default=LOG_GLOB,
        help="Glob pattern to locate llama-server logs for live progress.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print full model reasoning/thinking trace if available.",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        choices=["low", "medium", "high"],
        default=None,
        help="Set reasoning effort level for thinking models (omitted if not set).",
    )
    parser.add_argument(
        "--haystack-file",
        type=str,
        default=None,
        metavar="FILE",
        help="Path to an external text file to use as haystack instead of synthetic logs.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Path to save benchmark results as JSON (appends if file contains a JSON list).",
    )
    parser.add_argument(
        "-s",
        "--silent",
        action="store_true",
        help="Suppress console output (useful with -o/--output).",
    )
    parser.add_argument(
        "-r",
        "--read-report",
        type=str,
        default=None,
        metavar="FILE",
        help="Render a summary table from a saved JSON report file and exit.",
    )
    parser.add_argument(
        "--read-report-to-csv",
        type=str,
        default=None,
        metavar="FILE",
        help="Render a summary from a saved JSON report file as CSV and exit.",
    )
    parser.add_argument(
        "-l",
        "--list-models",
        action="store_true",
        help="Query the endpoint for available models and exit.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {get_version()}",
    )

    return parser.parse_args()


def build_config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    return BenchmarkConfig(
        target_tokens=args.tokens,
        token_ratio=args.token_ratio,
        model=args.model,
        base_url=args.base_url,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        haystack_file=args.haystack_file,
        gpu_id=args.gpu_id,
        log_glob=args.log_glob,
        output_path=args.output,
    )


def _has_attached_console() -> bool:
    """Returns False when launched without a console (e.g. Windows double-click / shortcut)."""
    return sys.stdout is not None and sys.stderr is not None


def _show_gui_error(message: str) -> None:
    """Displays a fallback error popup when stderr is unavailable."""
    with suppress(Exception):
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("NIAH Benchmark Error", message)
        root.destroy()


def main() -> None:
    has_console = _has_attached_console()
    if not has_console:
        devnull = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
        if sys.stdout is None:
            sys.stdout = devnull
        if sys.stderr is None:
            sys.stderr = devnull

    args = parse_args()
    presenter = (
        ConsolePresenter(verbose=args.verbose)
        if (not args.silent and has_console)
        else None
    )

    cli_only_action = bool(
        args.read_report or args.read_report_to_csv or args.list_models or args.silent
    )
    launch_in_gui = args.gui or (not has_console and not cli_only_action)

    try:
        if launch_in_gui:
            try:
                from niah_benchmark.gui.app import launch_gui
            except ImportError as exc:
                raise BenchmarkError(
                    f"GUI dependencies are not available: {exc}"
                ) from exc

            launch_gui(initial_config=build_config_from_args(args))
            return

        if args.read_report:
            records = load_report_records(args.read_report)
            print(format_report_table(records, source_label=args.read_report))
            return

        if args.read_report_to_csv:
            records = load_report_records(args.read_report_to_csv)
            csv_out = format_report_csv(records)
            if csv_out:
                sys.stdout.write(csv_out)
            return

        if args.list_models:
            models = list_available_models(args.base_url)
            print_models_list(args.base_url, models)
            return

        config = build_config_from_args(args)
        result = run_benchmark(
            config=config,
            on_event=presenter.handle_event if presenter else None,
        )
        if presenter:
            presenter.print_result(result, output_path=config.output_path)

    except BenchmarkError as e:
        if presenter:
            presenter.clear_status_line()
        if has_console:
            print(f"[ERROR] {e}", file=sys.stderr)
        else:
            _show_gui_error(str(e))
        sys.exit(1)
    except KeyboardInterrupt:
        if presenter:
            presenter.clear_status_line()
        if not args.silent and has_console:
            print("[!] Benchmark interrupted by user.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
