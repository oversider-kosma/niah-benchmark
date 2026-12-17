from pathlib import Path

from niah_benchmark.events import (
    BenchmarkEvent,
    BenchmarkStartedEvent,
    HaystackGeneratingEvent,
    LogMessageEvent,
    ProgressTickEvent,
)
from niah_benchmark.models import BenchmarkResult, ModelInfo
from niah_benchmark.utils import format_duration


class ConsolePresenter:
    """Renders benchmark events and final results to stdout."""

    SPINNER = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
        self._spin_idx = 0
        self._last_line_len = 0

    def clear_status_line(self) -> None:
        if self._last_line_len > 0:
            print("\r" + " " * self._last_line_len + "\r", end="", flush=True)
            self._last_line_len = 0

    def _print_clean(self, msg: str) -> None:
        self.clear_status_line()
        print(msg, flush=True)

    def handle_event(self, event: BenchmarkEvent) -> None:
        match event:
            case LogMessageEvent(level=level, message=msg):
                prefix = "[!]" if level == "warning" else "[*]"
                self._print_clean(f"{prefix} {msg}")

            case HaystackGeneratingEvent(
                target_tokens=target_tokens,
                total_words=total_words,
                token_ratio=token_ratio,
                haystack_file=haystack_file,
            ):
                if haystack_file:
                    self._print_clean(
                        f"[*] Loading haystack from '{Path(haystack_file)}' "
                        f"(~{target_tokens:,} target tokens, {total_words:,} words @ ratio={token_ratio})..."
                    )
                else:
                    self._print_clean(
                        f"[*] Generating synthetic log haystack "
                        f"(~{target_tokens:,} target tokens, {total_words:,} words @ ratio={token_ratio})..."
                    )

            case BenchmarkStartedEvent() as ev:
                self._print_clean(f"[*] Model:       {ev.model}")
                if ev.reasoning_effort:
                    self._print_clean(f"[*] Effort:      {ev.reasoning_effort}")
                self._print_clean(f"[*] Endpoint:    {ev.api_url}")

                if ev.baseline_vram:
                    v = ev.baseline_vram
                    self._print_clean(
                        f"[*] GPU {v['gpu_id']} VRAM (baseline): {v['used_mb']:,.0f} / "
                        f"{v['total_mb']:,.0f} MB ({v['utilization_pct']:.1f}%)"
                    )

                self._print_clean(f"[*] Prompt size: {ev.prompt_chars:,} chars")
                self._print_clean("[*] Embedded needles:")
                for label, code in ev.secrets.items():
                    self._print_clean(f"    • {label}: {code}")

            case ProgressTickEvent() as tick:
                ch = self.SPINNER[self._spin_idx % len(self.SPINNER)]
                self._spin_idx += 1
                elapsed_str = format_duration(tick.elapsed_sec)

                if tick.phase == "generating":
                    line_text = (
                        f"{ch} Generating... {tick.stream_chunks:,} chunks | "
                        f"~{tick.gen_rate_chs:5.1f} ch/s | Elapsed: {elapsed_str}"
                    )
                elif (
                    tick.phase == "prefill_progress"
                    and tick.progress_pct is not None
                    and tick.n_tokens is not None
                ):
                    eta = (
                        format_duration(tick.eta_sec)
                        if tick.eta_sec is not None
                        else "--:--:--"
                    )
                    bar_len = 20
                    filled = int(bar_len * tick.progress_pct)
                    bar = "█" * filled + "░" * (bar_len - filled)
                    line_text = (
                        f"{ch} Prefilling [{bar}] {tick.progress_pct * 100:5.1f}% | "
                        f"{tick.n_tokens:,}/{tick.total_tokens_est:,} tok | "
                        f"{tick.prefill_tps or 0:5.1f} t/s | Elapsed: {elapsed_str} | ETA: {eta}"
                    )
                else:
                    line_text = (
                        f"{ch} Prefilling prompt (~{tick.total_tokens_est:,} tok)... "
                        f"Elapsed: {elapsed_str}"
                    )

                padded = line_text.ljust(self._last_line_len)
                self._last_line_len = len(line_text)
                print(f"\r{padded}", end="", flush=True)

            case _:
                # StreamDeltaEvent intentionally ignored in compact CLI progress mode
                pass

    def print_result(
        self, result: BenchmarkResult, output_path: str | None = None
    ) -> None:
        self.clear_status_line()
        r = result.report
        elapsed = r["elapsed_sec"]

        print("\n\n=== BENCHMARK RESULTS ===")
        print(f"Total time:   {elapsed / 60:.2f} min ({elapsed:.1f} s)")
        if r.get("ttft_sec") is not None:
            print(f"TTFT:         {r['ttft_sec']:.2f} s")

        token_str = (
            f"{r.get('prompt_tokens') or '?'} prompt | "
            f"{r.get('completion_tokens') or '?'} completion"
        )
        if r.get("reasoning_tokens") is not None:
            token_str += f" ({r['reasoning_tokens']} reasoning)"
        print(f"Tokens:       {token_str}")

        speed_parts = []
        if r.get("prefill_tps"):
            speed_parts.append(f"prefill {r['prefill_tps']:.1f} tok/s")
        if r.get("generation_tps"):
            speed_parts.append(f"generation {r['generation_tps']:.2f} tok/s")
        if speed_parts:
            print(f"Throughput:   {' | '.join(speed_parts)}")

        vram = r.get("vram")
        if vram:
            print(
                f"Peak VRAM:    {vram['peak_used_mb']:,.0f} / {vram['total_mb']:,.0f} MB "
                f"({vram['peak_utilization_pct']:.1f}%, +{vram['delta_mb']:,.0f} MB delta)"
            )

        for warn in result.warnings:
            if "VRAM" in warn or "max_tokens" in warn:
                print(f"[!] WARNING: {warn}")

        reasoning = r.get("reasoning")
        if reasoning:
            if self.verbose:
                print(f"\n[Reasoning Trace ({len(reasoning):,} chars)]:\n{reasoning}")
            else:
                print(
                    f"\n[Reasoning Trace]: {len(reasoning):,} chars hidden (use -v to display)"
                )

        print(f"\n[Model Response]:\n{r.get('answer') or '<EMPTY>'}\n")

        print("=== NEEDLE VERIFICATION ===")
        for label, info in r["needles"].items():
            if info["found"]:
                print(f"  [PASS] {label}: {info['expected']}")
            else:
                print(f"  [FAIL] {label}: expected {info['expected']}")

        print(f"\nScore: {r['score']} needles retrieved.")

        if output_path and result.saved_total_runs is not None:
            print(
                f"[*] Report saved to: {output_path} (total runs in file: {result.saved_total_runs})"
            )


def print_models_list(base_url: str, models: list[ModelInfo]) -> None:
    if not models:
        print(
            f"[*] Endpoint {base_url.rstrip('/')}/v1/models returned an empty model list."
        )
        return

    print(f"[*] Available models at {base_url}:")
    for m in models:
        if m.context_length:
            print(f"  • {m.id}  (context: {m.context_length:,} tokens)")
        else:
            print(f"  • {m.id}")
