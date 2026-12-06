import csv
import json
import os
import sys


def save_report(output_path: str, record: dict) -> None:
    records = []
    if os.path.exists(output_path):
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            records = existing if isinstance(existing, list) else [existing]
        except OSError, json.JSONDecodeError:
            records = []

    records.append(record)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"[*] Report saved to: {output_path} (total runs in file: {len(records)})")


def load_report_records(report_path: str) -> list[dict]:
    if not os.path.isfile(report_path):
        print(f"[ERROR] Report file not found: {report_path}", file=sys.stderr)
        sys.exit(1)

    try:
        with open(report_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"[ERROR] Failed to parse JSON report: {e}", file=sys.stderr)
        sys.exit(1)

    return data if isinstance(data, list) else [data]


def render_report_csv(report_path: str) -> None:
    records = load_report_records(report_path)
    if not records:
        return

    fieldnames = [
        "run",
        "timestamp",
        "model",
        "reasoning_effort",
        "target_tokens",
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "prefill_tps",
        "generation_tps",
        "ttft_sec",
        "peak_vram_mb",
        "delta_vram_mb",
        "elapsed_sec",
        "passed_count",
        "total_needles",
        "score",
        "finish_reason",
    ]

    writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
    writer.writeheader()
    for idx, r in enumerate(records, 1):
        vram = r.get("vram") or {}
        writer.writerow(
            {
                "run": idx,
                "timestamp": r.get("timestamp", ""),
                "model": r.get("model", ""),
                "reasoning_effort": r.get("reasoning_effort") or "",
                "target_tokens": r.get("target_tokens", ""),
                "prompt_tokens": r.get("prompt_tokens", ""),
                "completion_tokens": r.get("completion_tokens", ""),
                "reasoning_tokens": r.get("reasoning_tokens")
                if r.get("reasoning_tokens") is not None
                else "",
                "prefill_tps": r.get("prefill_tps")
                if r.get("prefill_tps") is not None
                else "",
                "generation_tps": r.get("generation_tps")
                if r.get("generation_tps") is not None
                else "",
                "peak_vram_mb": vram.get("peak_used_mb", ""),
                "delta_vram_mb": vram.get("delta_mb", ""),
                "elapsed_sec": r.get("elapsed_sec", ""),
                "passed_count": r.get("passed_count", ""),
                "total_needles": r.get("total_needles", ""),
                "score": r.get("score", ""),
                "finish_reason": r.get("finish_reason", ""),
            }
        )


def render_report_table(report_path: str) -> None:
    records = load_report_records(report_path)
    if not records:
        print(f"[*] Report file '{report_path}' is empty.")
        return

    headers = [
        "#",
        "Model",
        "Effort",
        "Prompt Tok",
        "Prefill (t/s)",
        "Gen (t/s)",
        "Peak VRAM",
        "Time",
        "Score",
    ]
    rows: list[list[str]] = []

    for idx, r in enumerate(records, 1):
        vram = r.get("vram") or {}
        peak_mb = vram.get("peak_used_mb")
        delta_mb = vram.get("delta_mb")
        if peak_mb is not None:
            vram_str = (
                f"{peak_mb:,.0f}M (+{delta_mb:,.0f}M)"
                if delta_mb
                else f"{peak_mb:,.0f}M"
            )
        else:
            vram_str = "-"

        prompt_tok = r.get("prompt_tokens") or r.get("target_tokens")
        prefill = r.get("prefill_tps")
        gen = r.get("generation_tps")
        elapsed = r.get("elapsed_sec")

        rows.append(
            [
                str(idx),
                str(r.get("model") or "-"),
                str(r.get("reasoning_effort") or "-"),
                f"{prompt_tok:,}" if isinstance(prompt_tok, int) else "-",
                f"{prefill:.1f}" if isinstance(prefill, (int, float)) else "-",
                f"{gen:.2f}" if isinstance(gen, (int, float)) else "-",
                vram_str,
                f"{elapsed:.1f}s" if isinstance(elapsed, (int, float)) else "-",
                str(r.get("score") or "-"),
            ]
        )

    col_widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
    right_align = {0, 3, 4, 5, 6, 7, 8}

    def fmt_row(cells: list[str]) -> str:
        formatted = [
            cell.rjust(col_widths[i]) if i in right_align else cell.ljust(col_widths[i])
            for i, cell in enumerate(cells)
        ]
        return " | ".join(formatted)

    sep = "-+-".join("-" * w for w in col_widths)
    print(f"\n[*] Benchmark summary ({report_path}):\n")
    print(fmt_row(headers))
    print(sep)
    for row in rows:
        print(fmt_row(row))
    print()
