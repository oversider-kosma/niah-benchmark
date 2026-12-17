import os
import threading
import time
from collections.abc import Callable

from niah_benchmark.client import execute_chat_completion, extract_response_parts
from niah_benchmark.events import (
    BenchmarkEvent,
    BenchmarkStartedEvent,
    LogMessageEvent,
)
from niah_benchmark.haystack import generate_multi_needle_haystack
from niah_benchmark.models import (
    BenchmarkConfig,
    BenchmarkResult,
    ConfigurationError,
)
from niah_benchmark.reporting import save_report
from niah_benchmark.telemetry import (
    HAS_PYNVML,
    BenchmarkMetrics,
    compute_speeds,
    monitor_progress_and_logs,
    monitor_vram_peak,
    query_vram_snapshot,
)
from niah_benchmark.utils import get_api_key


def run_benchmark(
    config: BenchmarkConfig,
    on_event: Callable[[BenchmarkEvent], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> BenchmarkResult:
    """Executes a single NIAH benchmark run and returns structured results."""
    if config.token_ratio <= 0:
        raise ConfigurationError("--token-ratio must be greater than 0.")

    if config.haystack_file and not os.path.isfile(config.haystack_file):
        raise ConfigurationError(f"Haystack file not found: {config.haystack_file}")

    api_url = f"{config.base_url.rstrip('/')}/v1/chat/completions"
    api_key = get_api_key() if config.api_key is None else config.api_key.strip()
    warnings: list[str] = []

    def emit_warning(msg: str) -> None:
        warnings.append(msg)
        if on_event:
            on_event(LogMessageEvent(level="warning", message=msg))

    if not api_key:
        emit_warning(
            "Neither NIAH_API_KEY nor OPENAI_API_KEY is set. Sending unauthenticated request."
        )

    haystack, secrets = generate_multi_needle_haystack(
        config.target_tokens,
        config.token_ratio,
        haystack_file=config.haystack_file,
        on_event=on_event,
    )

    prompt = (
        f"{haystack}\n\n"
        "--- END OF LOGS ---\n"
        "Based strictly on the logs above, list the override codes for all four sectors "
        "(ALPHA, BETA, GAMMA, and DELTA). Reply with the exact codes."
    )

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": config.max_tokens,
    }
    if config.model:
        payload["model"] = config.model
    if config.reasoning_effort:
        payload["reasoning_effort"] = config.reasoning_effort

    baseline_vram = query_vram_snapshot(config.gpu_id)
    if not baseline_vram and not HAS_PYNVML:
        emit_warning("pynvml not installed; skipping VRAM monitoring.")

    if on_event:
        on_event(
            BenchmarkStartedEvent(
                model=config.model or "<server default>",
                reasoning_effort=config.reasoning_effort,
                api_url=api_url,
                prompt_chars=len(prompt),
                secrets=secrets,
                baseline_vram=baseline_vram,
            )
        )

    metrics = BenchmarkMetrics(start_time=time.time())
    if baseline_vram:
        metrics.peak_vram_used_mb = baseline_vram["used_mb"]
        metrics.current_vram_used_mb = baseline_vram["used_mb"]

    stop_event = threading.Event()

    def _bridge_cancel() -> None:
        if cancel_event:
            cancel_event.wait()
            stop_event.set()

    cancel_bridge_thread = None
    if cancel_event:
        cancel_bridge_thread = threading.Thread(target=_bridge_cancel, daemon=True)
        cancel_bridge_thread.start()

    log_thread = threading.Thread(
        target=monitor_progress_and_logs,
        args=(stop_event, config.target_tokens, metrics, config.log_glob, on_event),
        daemon=True,
    )
    vram_thread = threading.Thread(
        target=monitor_vram_peak,
        args=(stop_event, config.gpu_id, metrics),
        daemon=True,
    )
    log_thread.start()
    vram_thread.start()

    try:
        data = execute_chat_completion(
            api_url,
            headers,
            payload,
            metrics,
            on_event=on_event,
            cancel_event=cancel_event,
        )
    finally:
        stop_event.set()
        log_thread.join(timeout=1.0)
        vram_thread.join(timeout=1.0)

    end_time = time.time()
    elapsed = end_time - metrics.start_time

    choice = data["choices"][0]
    finish_reason = choice.get("finish_reason")
    answer, reasoning = extract_response_parts(choice["message"])

    usage = data.get("usage") or {}
    comp_details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = comp_details.get("reasoning_tokens")

    prompt_tps, gen_tps, ttft = compute_speeds(data, metrics, end_time)

    with metrics.lock:
        peak_used_mb = (
            round(metrics.peak_vram_used_mb, 1) if metrics.peak_vram_used_mb else None
        )

    vram_report = None
    if baseline_vram and peak_used_mb is not None:
        total_mb = baseline_vram["total_mb"]
        delta_mb = round(max(0.0, peak_used_mb - baseline_vram["used_mb"]), 1)
        peak_pct = round((peak_used_mb / total_mb) * 100, 1)
        vram_report = {
            "gpu_id": config.gpu_id,
            "baseline_used_mb": baseline_vram["used_mb"],
            "peak_used_mb": peak_used_mb,
            "delta_mb": delta_mb,
            "total_mb": total_mb,
            "peak_utilization_pct": peak_pct,
        }
        if peak_pct >= 95.0:
            warnings.append("Peak VRAM exceeded 95% — dangerously close to OOM!")

    if finish_reason == "length":
        warnings.append(
            f"Generation hit max_tokens ({config.max_tokens}) limit! "
            "Model may have run out of tokens while thinking."
        )

    needle_results = {}
    passed = 0
    for label, code in secrets.items():
        found = code in answer
        needle_results[label] = {"expected": code, "found": found}
        if found:
            passed += 1

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": config.model or "server_default",
        "reasoning_effort": config.reasoning_effort,
        "target_tokens": config.target_tokens,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": reasoning_tokens,
        "elapsed_sec": round(elapsed, 2),
        "prefill_tps": round(prompt_tps, 2) if prompt_tps else None,
        "generation_tps": round(gen_tps, 2) if gen_tps else None,
        "ttft_sec": round(ttft, 2) if ttft is not None else None,
        "finish_reason": finish_reason,
        "score": f"{passed}/{len(secrets)}",
        "passed_count": passed,
        "total_needles": len(secrets),
        "needles": needle_results,
        "vram": vram_report,
        "answer": answer,
        "reasoning": reasoning or None,
        "haystack_source": config.haystack_file or "synthetic_logs",
    }

    saved_total = None
    if config.output_path:
        saved_total = save_report(config.output_path, report)

    return BenchmarkResult(
        report=report,
        warnings=warnings,
        saved_total_runs=saved_total,
    )
