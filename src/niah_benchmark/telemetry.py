import os
import re
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from niah_benchmark.events import BenchmarkEvent, LogMessageEvent, ProgressTickEvent
from niah_benchmark.utils import get_latest_log_file

try:
    import pynvml

    HAS_PYNVML = True
except ImportError:
    HAS_PYNVML = False


TASK_TOKENS_RE = re.compile(r"\btask\.n_tokens\s*=\s*(\d+)")
PROGRESS_RE = re.compile(
    r"prompt processing,\s*n_tokens\s*=\s*(\d+),\s*progress\s*=\s*([\d.]+)"
    r"(?:.*?/\s*([\d.]+)\s*tokens per second)?"
)


@dataclass
class BenchmarkMetrics:
    start_time: float
    first_token_time: float | None = None
    prefill_end_time: float | None = None
    last_logged_prefill_tps: float | None = None
    log_progress: float | None = None
    log_n_tokens: int | None = None
    log_total_tokens: int | None = None
    stream_chunks: int = 0
    current_vram_used_mb: float | None = None
    peak_vram_used_mb: float | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


def monitor_progress_and_logs(
    stop_event: threading.Event,
    est_total_tokens: int,
    metrics: BenchmarkMetrics,
    log_glob: str,
    on_event: Callable[[BenchmarkEvent], None] | None = None,
) -> None:
    """Tails llama-server logs and emits structured ProgressTickEvent updates."""
    current_log_path: str | None = None
    log_file = None
    is_initial_attach = True

    last_n_tok: int | None = None
    last_n_tok_time: float | None = None

    try:
        while not stop_event.is_set():
            latest_path = get_latest_log_file(log_glob)
            if latest_path and latest_path != current_log_path:
                if log_file:
                    with suppress(OSError):
                        log_file.close()
                    log_file = None

                try:
                    new_file = open(latest_path, "r", encoding="utf-8", errors="ignore")  # noqa: SIM115
                    if is_initial_attach:
                        new_file.seek(0, os.SEEK_END)
                    else:
                        new_file.seek(0, os.SEEK_SET)
                        last_n_tok = None
                        last_n_tok_time = None

                    log_file = new_file
                    current_log_path = latest_path
                    action = "Monitoring" if is_initial_attach else "Switched to new"
                    if on_event:
                        on_event(
                            LogMessageEvent(
                                level="info",
                                message=f"{action} server log: {os.path.basename(latest_path)}",
                            )
                        )
                except OSError:
                    pass
                finally:
                    is_initial_attach = False
            elif is_initial_attach:
                is_initial_attach = False

            if log_file:
                while True:
                    line = log_file.readline()
                    if not line:
                        break

                    task_match = TASK_TOKENS_RE.search(line)
                    if task_match:
                        exact_total = int(task_match.group(1))
                        with metrics.lock:
                            metrics.log_total_tokens = exact_total

                    prog_match = PROGRESS_RE.search(line)
                    if prog_match:
                        now_line = time.time()
                        n_tok = int(prog_match.group(1))
                        prog = float(prog_match.group(2))
                        tps_str = prog_match.group(3)

                        if tps_str:
                            tps = float(tps_str)
                        elif (
                            last_n_tok is not None
                            and last_n_tok_time is not None
                            and n_tok > last_n_tok
                            and now_line > last_n_tok_time
                        ):
                            tps = (n_tok - last_n_tok) / (now_line - last_n_tok_time)
                        else:
                            tps = 0.0

                        last_n_tok = n_tok
                        last_n_tok_time = now_line

                        with metrics.lock:
                            tot = metrics.log_total_tokens or (
                                int(n_tok / prog) if prog > 0 else est_total_tokens
                            )
                            metrics.log_n_tokens = n_tok
                            metrics.log_progress = prog
                            metrics.log_total_tokens = tot
                            if tps > 0:
                                metrics.last_logged_prefill_tps = tps
                            if prog >= 1.0 and metrics.prefill_end_time is None:
                                metrics.prefill_end_time = now_line

            if on_event:
                now = time.time()
                elapsed = now - metrics.start_time

                with metrics.lock:
                    ttft_done = metrics.first_token_time is not None
                    first_tok = metrics.first_token_time
                    chunks = metrics.stream_chunks
                    prog = metrics.log_progress
                    n_tok = metrics.log_n_tokens
                    tot_tok = metrics.log_total_tokens or est_total_tokens
                    tps = metrics.last_logged_prefill_tps
                    cur_vram = metrics.current_vram_used_mb

                if ttft_done:
                    gen_elapsed = now - (first_tok or now)
                    rate = (chunks / gen_elapsed) if gen_elapsed > 0.2 else 0.0
                    on_event(
                        ProgressTickEvent(
                            phase="generating",
                            elapsed_sec=elapsed,
                            total_tokens_est=tot_tok,
                            stream_chunks=chunks,
                            gen_rate_chs=rate,
                            current_vram_mb=cur_vram,
                        )
                    )
                elif prog is not None and n_tok is not None:
                    rem_tokens = max(0, tot_tok - n_tok)
                    eta_sec = (rem_tokens / tps) if (tps and tps > 0) else None
                    on_event(
                        ProgressTickEvent(
                            phase="prefill_progress",
                            elapsed_sec=elapsed,
                            total_tokens_est=tot_tok,
                            progress_pct=min(prog, 1.0),
                            n_tokens=n_tok,
                            prefill_tps=tps,
                            eta_sec=eta_sec,
                            current_vram_mb=cur_vram,
                        )
                    )
                else:
                    on_event(
                        ProgressTickEvent(
                            phase="prefill_init",
                            elapsed_sec=elapsed,
                            total_tokens_est=tot_tok,
                            current_vram_mb=cur_vram,
                        )
                    )

            stop_event.wait(0.15)
    finally:
        if log_file:
            with suppress(OSError):
                log_file.close()


def query_vram_snapshot(gpu_id: int) -> dict[str, Any] | None:
    """Queries current VRAM usage for the specified GPU."""
    if not HAS_PYNVML:
        return None
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)

        used = int(info.used)
        total = int(info.total)
        free = int(info.free)
        mb = 1024**2

        return {
            "gpu_id": gpu_id,
            "used_mb": round(used / mb, 1),
            "total_mb": round(total / mb, 1),
            "free_mb": round(free / mb, 1),
            "utilization_pct": round((used / total) * 100, 1) if total > 0 else 0.0,
        }
    except pynvml.NVMLError:
        return None
    finally:
        with suppress(pynvml.NVMLError):
            pynvml.nvmlShutdown()


def monitor_vram_peak(
    stop_event: threading.Event,
    gpu_id: int,
    metrics: BenchmarkMetrics,
) -> None:
    """Polls GPU VRAM during inference to capture current and peak memory allocation."""
    if not HAS_PYNVML:
        return

    mb = 1024**2
    with suppress(pynvml.NVMLError):
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
            while not stop_event.is_set():
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                used_mb = int(info.used) / mb
                with metrics.lock:
                    metrics.current_vram_used_mb = used_mb
                    if (
                        metrics.peak_vram_used_mb is None
                        or used_mb > metrics.peak_vram_used_mb
                    ):
                        metrics.peak_vram_used_mb = used_mb
                stop_event.wait(0.25)
        finally:
            with suppress(pynvml.NVMLError):
                pynvml.nvmlShutdown()


def compute_speeds(
    data: dict,
    metrics: BenchmarkMetrics,
    end_time: float,
) -> tuple[float | None, float | None, float | None]:
    """Returns (prompt_tps, generation_tps, ttft_sec)."""
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}

    prompt_tps = timings.get("prompt_per_second")
    gen_tps = timings.get("predicted_per_second")

    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")

    with metrics.lock:
        first_tok = metrics.first_token_time
        prefill_end = metrics.prefill_end_time
        logged_tps = metrics.last_logged_prefill_tps

    boundary_time = first_tok or prefill_end
    ttft = (
        (boundary_time - metrics.start_time)
        if (boundary_time and boundary_time > metrics.start_time)
        else None
    )

    if not prompt_tps:
        if ttft and prompt_tokens:
            prompt_tps = prompt_tokens / ttft
        elif logged_tps:
            prompt_tps = logged_tps

    if not gen_tps and boundary_time and completion_tokens and end_time > boundary_time:
        gen_tps = completion_tokens / (end_time - boundary_time)

    return prompt_tps, gen_tps, ttft
