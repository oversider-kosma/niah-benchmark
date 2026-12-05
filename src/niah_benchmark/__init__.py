#!/usr/bin/env python3
"""Multi-Needle-In-A-Haystack (NIAH) benchmark script for local LLM servers."""

import argparse
import glob
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Optional

import requests

try:
    import pynvml

    HAS_PYNVML = True
except ImportError:
    HAS_PYNVML = False


DEFAULT_TOKENS = 10_000
DEFAULT_BASE_URL = "http://localhost:8888"
LOG_GLOB = os.path.expanduser("~/.unsloth/studio/logs/llama-server/*.log")

NEEDLE_POSITIONS = {
    "ALPHA (start, 2%)": 0.02,
    "BETA (mid-1, 35%)": 0.35,
    "GAMMA (mid-2, 65%)": 0.65,
    "DELTA (end, 95%)": 0.95,
}

FILLER_WORDS = [
    "system",
    "process",
    "data",
    "network",
    "protocol",
    "latency",
    "throughput",
    "memory",
    "allocation",
    "buffer",
    "cache",
    "register",
    "thread",
    "kernel",
    "module",
    "interface",
    "packet",
    "routing",
    "storage",
    "cluster",
    "node",
]

PROGRESS_RE = re.compile(
    r"prompt processing,\s*n_tokens\s*=\s*(\d+),\s*progress\s*=\s*([\d.]+),"
    r"\s*t\s*=\s*[\d.]+\s*s\s*/\s*([\d.]+)\s*tokens per second"
)
THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


@dataclass
class BenchmarkMetrics:
    start_time: float
    prefill_end_time: Optional[float] = None
    last_logged_prefill_tps: Optional[float] = None
    lock: threading.Lock = threading.Lock()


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
        "-o",
        "--output",
        type=str,
        default=None,
        help="Path to save benchmark results as JSON (appends if file contains a JSON list).",
    )

    return parser.parse_args()


def get_latest_log_file(pattern: str) -> Optional[str]:
    files = glob.glob(pattern)
    return max(files, key=os.path.getmtime) if files else None


def format_duration(seconds: float) -> str:
    if seconds <= 0 or seconds > 86400 * 7:
        return "--:--:--"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def monitor_llama_log(
    stop_event: threading.Event,
    est_total_tokens: int,
    metrics: BenchmarkMetrics,
    log_glob: str,
) -> None:
    log_path = get_latest_log_file(log_glob)
    if not log_path:
        print(f"[!] No server logs found matching '{log_glob}'. Progress bar disabled.")
        return

    print(f"[*] Monitoring server log: {os.path.basename(log_path)}\n")
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        f.seek(0, os.SEEK_END)
        while not stop_event.is_set():
            line = f.readline()
            if not line:
                time.sleep(0.25)
                continue

            match = PROGRESS_RE.search(line)
            if not match:
                continue

            n_tokens = int(match.group(1))
            progress = float(match.group(2))
            tps = float(match.group(3))

            total = int(n_tokens / progress) if progress > 0 else est_total_tokens
            rem_tokens = max(0, total - n_tokens)
            elapsed_sec = time.time() - metrics.start_time
            eta = format_duration(rem_tokens / tps) if tps > 0 else "--:--:--"

            with metrics.lock:
                if tps > 0:
                    metrics.last_logged_prefill_tps = tps
                if progress >= 1.0 and metrics.prefill_end_time is None:
                    metrics.prefill_end_time = time.time()

            bar_len = 45
            filled = int(bar_len * min(progress, 1.0))
            bar = "█" * filled + "░" * (bar_len - filled)

            status = (
                f"\r[{bar}] {progress * 100:5.1f}% | "
                f"{n_tokens:,} / ~{total:,} tok | "
                f"{tps:5.1f} t/s | Elapsed: {format_duration(elapsed_sec)} | ETA: {eta}   "
            )
            print(status, end="", flush=True)


def generate_multi_needle_haystack(target_tokens: int) -> tuple[str, dict[str, str]]:
    """Generates synthetic filler text with 4 needles embedded at specific depths."""
    total_words = int(target_tokens / 1.25)
    print(f"[*] Generating haystack (~{target_tokens:,} target tokens)...")

    secrets: dict[str, str] = {}
    insert_map: dict[int, str] = {}

    for label, ratio in NEEDLE_POSITIONS.items():
        sector_name = label.split()[0]
        code = f"{sector_name}-{random.randint(100000, 999999)}"
        secrets[label] = code

        word_idx = int(total_words * ratio)
        chunk_idx = (word_idx // 15) * 15
        insert_map[chunk_idx] = (
            f"\n[CRITICAL RECORD - SECTOR {sector_name}]: "
            f"The override code for sector {sector_name} is {code}.\n"
        )

    words = random.choices(FILLER_WORDS, k=total_words)
    chunks: list[str] = []
    for i in range(0, len(words), 15):
        if i in insert_map:
            chunks.append(insert_map[i])
        sentence = " ".join(words[i : i + 15]).capitalize() + "."
        chunks.append(sentence)

    return " ".join(chunks), secrets


def print_vram_utilization(gpu_id: int) -> None:
    if not HAS_PYNVML:
        print("[!] pynvml not installed; skipping VRAM check.")
        return

    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        total_mb = info.total / (1024**2)
        used_mb = info.used / (1024**2)
        free_mb = info.free / (1024**2)
        pct = (info.used / info.total) * 100
        print(
            f"[*] GPU {gpu_id} VRAM: {used_mb:,.0f} / {total_mb:,.0f} MB "
            f"({pct:.1f}% used, {free_mb:,.0f} MB free)"
        )
    except Exception as e:
        print(f"[!] Unable to query GPU {gpu_id} VRAM: {e}")
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def extract_response_parts(message: dict) -> tuple[str, str]:
    """Separates final answer from reasoning trace (supports both API field and <think> tags)."""
    raw_content = (message.get("content") or "").strip()
    reasoning = (message.get("reasoning_content") or "").strip()

    if not reasoning and "<think>" in raw_content:
        think_match = THINK_TAG_RE.search(raw_content)
        if think_match:
            reasoning = think_match.group(1).strip()
            raw_content = THINK_TAG_RE.sub("", raw_content).strip()
        elif raw_content.startswith("<think>"):
            # Handle unclosed <think> tag when truncated by max_tokens
            reasoning = raw_content[len("<think>") :].strip()
            raw_content = ""

    return raw_content, reasoning


def compute_speeds(
    data: dict,
    metrics: BenchmarkMetrics,
    end_time: float,
) -> tuple[Optional[float], Optional[float]]:
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}

    prompt_tps = timings.get("prompt_per_second")
    gen_tps = timings.get("predicted_per_second")

    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")

    with metrics.lock:
        prefill_end = metrics.prefill_end_time
        logged_tps = metrics.last_logged_prefill_tps

    if not prompt_tps and logged_tps:
        prompt_tps = logged_tps

    if prefill_end and prefill_end > metrics.start_time:
        if not prompt_tps and prompt_tokens:
            prompt_tps = prompt_tokens / (prefill_end - metrics.start_time)
        if not gen_tps and completion_tokens and end_time > prefill_end:
            gen_tps = completion_tokens / (end_time - prefill_end)

    return prompt_tps, gen_tps


def get_vram_stats(gpu_id: int) -> Optional[dict]:
    if not HAS_PYNVML:
        print("[!] pynvml not installed; skipping VRAM check.")
        return None

    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        stats = {
            "gpu_id": gpu_id,
            "used_mb": round(info.used / (1024**2), 1),
            "total_mb": round(info.total / (1024**2), 1),
            "free_mb": round(info.free / (1024**2), 1),
            "utilization_pct": round((info.used / info.total) * 100, 1),
        }
        print(
            f"[*] GPU {gpu_id} VRAM: {stats['used_mb']:,.0f} / {stats['total_mb']:,.0f} MB "
            f"({stats['utilization_pct']:.1f}% used, {stats['free_mb']:,.0f} MB free)"
        )
        return stats
    except Exception as e:
        print(f"[!] Unable to query GPU {gpu_id} VRAM: {e}")
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def save_report(output_path: str, record: dict) -> None:
    records = []
    if os.path.exists(output_path):
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            records = existing if isinstance(existing, list) else [existing]
        except Exception:
            records = []

    records.append(record)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"[*] Report saved to: {output_path} (total runs in file: {len(records)})")


def run_benchmark(args: argparse.Namespace) -> None:
    api_url = f"{args.base_url.rstrip('/')}/v1/chat/completions"
    api_key = os.getenv("UNSLOTH_API_KEY", "").strip()

    if not api_key:
        print(
            "[!] Warning: UNSLOTH_API_KEY is not set. Sending unauthenticated request."
        )

    haystack, secrets = generate_multi_needle_haystack(args.tokens)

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
    vram_stats = get_vram_stats(args.gpu_id)
    print(f"[*] Prompt size: {len(prompt):,} chars")
    print("[*] Embedded needles:")
    for label, code in secrets.items():
        print(f"    • {label}: {code}")

    metrics = BenchmarkMetrics(start_time=time.time())
    stop_event = threading.Event()
    monitor_thread = threading.Thread(
        target=monitor_llama_log,
        args=(stop_event, args.tokens, metrics, args.log_glob),
        daemon=True,
    )
    monitor_thread.start()

    try:
        response = requests.post(api_url, json=payload, headers=headers, timeout=None)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"\n\n[ERROR] Request failed: {e}")
        return
    finally:
        stop_event.set()
        monitor_thread.join(timeout=1.0)

    end_time = time.time()
    elapsed = end_time - metrics.start_time
    data = response.json()

    choice = data["choices"][0]
    finish_reason = choice.get("finish_reason")
    answer, reasoning = extract_response_parts(choice["message"])

    usage = data.get("usage") or {}
    comp_details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = comp_details.get("reasoning_tokens")

    prompt_tps, gen_tps = compute_speeds(data, metrics, end_time)

    print("\n\n=== BENCHMARK RESULTS ===")
    print(f"Total time:   {elapsed / 60:.2f} min ({elapsed:.1f} s)")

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
            "finish_reason": finish_reason,
            "score": f"{passed}/{len(secrets)}",
            "passed_count": passed,
            "total_needles": len(secrets),
            "needles": needle_results,
            "vram": vram_stats,
            "answer": answer,
            "reasoning": reasoning or None,
        }
        save_report(args.output, report)


def main() -> None:
    args = parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
