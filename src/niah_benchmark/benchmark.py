import argparse
import os
import sys
import threading
import time

import requests

from niah_benchmark.client import execute_chat_completion, extract_response_parts
from niah_benchmark.haystack import generate_multi_needle_haystack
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


def run_benchmark(args: argparse.Namespace) -> None:
    api_url = f"{args.base_url.rstrip('/')}/v1/chat/completions"
    api_key = get_api_key()

    if not api_key:
        print(
            "[!] Warning: Neither NIAH_API_KEY nor OPENAI_API_KEY is set. Sending unauthenticated request."
        )

    if args.token_ratio <= 0:
        print("[ERROR] --token-ratio must be greater than 0.", file=sys.stderr)
        sys.exit(1)

    if args.haystack_file and not os.path.isfile(args.haystack_file):
        print(f"[ERROR] Haystack file not found: {args.haystack_file}", file=sys.stderr)
        sys.exit(1)

    haystack, secrets = generate_multi_needle_haystack(
        args.tokens,
        args.token_ratio,
        haystack_file=args.haystack_file,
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
        "max_tokens": args.max_tokens,
    }
    if args.model:
        payload["model"] = args.model
    if args.reasoning_effort:
        payload["reasoning_effort"] = args.reasoning_effort

    print(f"[*] Model:       {args.model or '<server default>'}")
    if args.reasoning_effort:
        print(f"[*] Effort:      {args.reasoning_effort}")
    print(f"[*] Endpoint:    {api_url}")

    baseline_vram = query_vram_snapshot(args.gpu_id)
    if baseline_vram:
        print(
            f"[*] GPU {args.gpu_id} VRAM (baseline): {baseline_vram['used_mb']:,.0f} / "
            f"{baseline_vram['total_mb']:,.0f} MB ({baseline_vram['utilization_pct']:.1f}%)"
        )
    elif not HAS_PYNVML:
        print("[!] pynvml not installed; skipping VRAM monitoring.")

    print(f"[*] Prompt size: {len(prompt):,} chars")
    print("[*] Embedded needles:")
    for label, code in secrets.items():
        print(f"    • {label}: {code}")

    metrics = BenchmarkMetrics(start_time=time.time())
    if baseline_vram:
        metrics.peak_vram_used_mb = baseline_vram["used_mb"]

    stop_event = threading.Event()
    log_thread = threading.Thread(
        target=monitor_progress_and_logs,
        args=(stop_event, args.tokens, metrics, args.log_glob),
        daemon=True,
    )
    vram_thread = threading.Thread(
        target=monitor_vram_peak,
        args=(stop_event, args.gpu_id, metrics),
        daemon=True,
    )
    log_thread.start()
    vram_thread.start()

    try:
        data = execute_chat_completion(api_url, headers, payload, metrics)
    except requests.exceptions.RequestException as e:
        print(f"\n\n[ERROR] Request failed: {e}", file=sys.stderr)
        return

    finally:
        stop_event.set()
        log_thread.join(timeout=1.0)
        vram_thread.join(timeout=1.0)

    end_time = time.time()
    elapsed = end_time - metrics.start_time

    prompt_tps, gen_tps, ttft = compute_speeds(data, metrics, end_time)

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
            "gpu_id": args.gpu_id,
            "baseline_used_mb": baseline_vram["used_mb"],
            "peak_used_mb": peak_used_mb,
            "delta_mb": delta_mb,
            "total_mb": total_mb,
            "peak_utilization_pct": peak_pct,
        }

    print("\n\n=== BENCHMARK RESULTS ===")
    print(f"Total time:   {elapsed / 60:.2f} min ({elapsed:.1f} s)")
    if ttft is not None:
        print(f"TTFT:         {ttft:.2f} s")

    token_str = (
        f"{usage.get('prompt_tokens', '?')} prompt | "
        f"{usage.get('completion_tokens', '?')} completion"
    )
    if reasoning_tokens is not None:
        token_str += f" ({reasoning_tokens} reasoning)"
    print(f"Tokens:       {token_str}")

    speed_parts = []
    if prompt_tps:
        speed_parts.append(f"prefill {prompt_tps:.1f} tok/s")
    if gen_tps:
        speed_parts.append(f"generation {gen_tps:.2f} tok/s")
    if speed_parts:
        print(f"Throughput:   {' | '.join(speed_parts)}")

    if vram_report:
        print(
            f"Peak VRAM:    {vram_report['peak_used_mb']:,.0f} / {vram_report['total_mb']:,.0f} MB "
            f"({vram_report['peak_utilization_pct']:.1f}%, +{vram_report['delta_mb']:,.0f} MB delta)"
        )
        if vram_report["peak_utilization_pct"] >= 95.0:
            print("[!] WARNING: Peak VRAM exceeded 95% — dangerously close to OOM!")

    if finish_reason == "length":
        print(
            f"[!] WARNING: Generation hit max_tokens ({args.max_tokens}) limit! "
            "Model may have run out of tokens while thinking."
        )

    if reasoning:
        if args.verbose:
            print(f"\n[Reasoning Trace ({len(reasoning):,} chars)]:\n{reasoning}")
        else:
            print(
                f"\n[Reasoning Trace]: {len(reasoning):,} chars hidden (use -v to display)"
            )

    print(f"\n[Model Response]:\n{answer or '<EMPTY>'}\n")

    print("=== NEEDLE VERIFICATION ===")
    needle_results = {}
    passed = 0
    for label, code in secrets.items():
        found = code in answer
        needle_results[label] = {"expected": code, "found": found}
        if found:
            print(f"  [PASS] {label}: {code}")
            passed += 1
        else:
            print(f"  [FAIL] {label}: expected {code}")

    print(f"\nScore: {passed}/{len(secrets)} needles retrieved.")

    if args.output:
        report = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "model": args.model or "server_default",
            "reasoning_effort": args.reasoning_effort,
            "target_tokens": args.tokens,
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
            "haystack_source": args.haystack_file or "synthetic_logs",
        }
        save_report(args.output, report)
