import argparse
import contextlib
import os
import sys

from niah_benchmark.benchmark import run_benchmark
from niah_benchmark.client import list_available_models
from niah_benchmark.defaults import (
    DEFAULT_BASE_URL,
    DEFAULT_TOKEN_RATIO,
    DEFAULT_TOKENS,
    LOG_GLOB,
)
from niah_benchmark.reporting import render_report_csv, render_report_table
from niah_benchmark.utils import get_version


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a Multi-Needle-In-A-Haystack (NIAH) retrieval benchmark.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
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


def main() -> None:
    args = parse_args()
    try:
        if args.read_report:
            render_report_table(args.read_report)
            return

        if args.read_report_to_csv:
            render_report_csv(args.read_report_to_csv)
            return

        if args.list_models:
            list_available_models(args.base_url)
            return

        if args.silent:
            with (
                open(os.devnull, "w", encoding="utf-8") as devnull,
                contextlib.redirect_stdout(devnull),
            ):
                run_benchmark(args)
        else:
            run_benchmark(args)
    except KeyboardInterrupt:
        if not args.silent:
            print(
                "\r" + " " * 100 + "\r[!] Benchmark interrupted by user.",
                file=sys.stderr,
            )
        sys.exit(130)


if __name__ == "__main__":
    main()
