from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

import customtkinter as ctk

from niah_benchmark.benchmark import run_benchmark
from niah_benchmark.client import list_available_models
from niah_benchmark.defaults import (
    DEFAULT_BASE_URL,
    DEFAULT_TOKEN_RATIO,
    DEFAULT_TOKENS,
    LOG_GLOB,
)
from niah_benchmark.events import (
    BenchmarkEvent,
    BenchmarkStartedEvent,
    HaystackGeneratingEvent,
    LogMessageEvent,
    ProgressTickEvent,
    StreamDeltaEvent,
)
from niah_benchmark.gui.report_dialog import ReportViewerDialog
from niah_benchmark.models import (
    BenchmarkCancelledError,
    BenchmarkConfig,
    BenchmarkError,
    BenchmarkResult,
    ModelInfo,
)
from niah_benchmark.utils import format_duration, get_api_key, get_version

TOKEN_PRESETS = ["8192", "16384", "32768", "65536", "131072", "262144"]


@dataclass(slots=True)
class _ModelsLoadedMsg:
    models: list[ModelInfo]


@dataclass(slots=True)
class _ModelsErrorMsg:
    error: str


@dataclass(slots=True)
class _RunFinishedMsg:
    result: BenchmarkResult


@dataclass(slots=True)
class _RunErrorMsg:
    error: str
    cancelled: bool = False


_QueueItem = (
    BenchmarkEvent | _ModelsLoadedMsg | _ModelsErrorMsg | _RunFinishedMsg | _RunErrorMsg
)


class NiahBenchmarkApp(ctk.CTk):
    """Main CustomTkinter window mirroring all NIAH CLI options and live telemetry."""

    def __init__(self, initial_config: BenchmarkConfig | None = None) -> None:
        super().__init__()
        cfg = initial_config or BenchmarkConfig()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title(f"NIAH Benchmark v{get_version()}")
        self.geometry("1160x760")
        self.minsize(980, 660)

        assets_dir = Path(__file__).resolve().parent / "assets"
        if sys.platform.startswith("win") and (assets_dir / "icon.ico").is_file():
            self.iconbitmap(str(assets_dir / "icon.ico"))
        elif (assets_dir / "icon.png").is_file():
            self._icon_image = tk.PhotoImage(file=str(assets_dir / "icon.png"))
            self.iconphoto(True, self._icon_image)

        self._queue: queue.Queue[_QueueItem] = queue.Queue()
        self._cancel_event: threading.Event | None = None
        self._is_running = False
        self._last_report_path: str | None = cfg.output_path

        self._init_vars(cfg)
        self._build_layout()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(60, self._poll_queue)

    def _init_vars(self, cfg: BenchmarkConfig) -> None:
        initial_key = cfg.api_key if cfg.api_key is not None else get_api_key()

        self._base_url_var = ctk.StringVar(value=cfg.base_url or DEFAULT_BASE_URL)
        self._api_key_var = ctk.StringVar(value=initial_key)
        self._api_key_hint_var = ctk.StringVar()
        self._model_var = ctk.StringVar(value=cfg.model or "")
        self._effort_var = ctk.StringVar(value=cfg.reasoning_effort or "none")
        self._tokens_var = ctk.StringVar(value=str(cfg.target_tokens or DEFAULT_TOKENS))
        self._ratio_var = ctk.StringVar(
            value=str(cfg.token_ratio or DEFAULT_TOKEN_RATIO)
        )
        self._max_tokens_var = ctk.StringVar(value=str(cfg.max_tokens))
        self._haystack_var = ctk.StringVar(value=cfg.haystack_file or "")
        self._gpu_id_var = ctk.StringVar(value=str(cfg.gpu_id))
        self._log_glob_var = ctk.StringVar(value=cfg.log_glob or LOG_GLOB)
        self._output_var = ctk.StringVar(value=cfg.output_path or "")

        self._live_stream_var = ctk.BooleanVar(value=True)
        self._show_reasoning_var = ctk.BooleanVar(value=True)
        self._theme_var = ctk.StringVar(value="Dark")

        self._status_var = ctk.StringVar(value="Idle — ready to run.")
        self._telemetry_var = ctk.StringVar(value="Waiting for benchmark start...")
        self._metric_vars: dict[str, ctk.StringVar] = {
            "time": ctk.StringVar(value="—"),
            "ttft": ctk.StringVar(value="—"),
            "prefill": ctk.StringVar(value="—"),
            "gen": ctk.StringVar(value="—"),
            "vram": ctk.StringVar(value="—"),
            "score": ctk.StringVar(value="—"),
        }

        self._api_key_var.trace_add("write", lambda *_: self._update_api_key_hint())

    def _update_api_key_hint(self) -> None:
        has_key = bool(self._api_key_var.get().strip())
        if has_key:
            self._api_key_hint_var.set("Authenticated (Bearer token configured)")
            if hasattr(self, "_api_key_hint_label"):
                self._api_key_hint_label.configure(text_color=("#2e7d32", "#66bb6a"))
        else:
            self._api_key_hint_var.set("Request will be not authenticated")
            if hasattr(self, "_api_key_hint_label"):
                self._api_key_hint_label.configure(text_color=("#b45309", "#f59e0b"))

    def _on_theme_change(self, value: str) -> None:
        ctk.set_appearance_mode(value.lower())

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=0, minsize=380)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_main_panel()

    def _build_sidebar(self) -> None:
        side = ctk.CTkScrollableFrame(
            self, width=365, label_text="Benchmark Configuration"
        )
        side.grid(row=0, column=0, padx=(12, 6), pady=12, sticky="nsew")
        side.grid_columnconfigure(1, weight=1)

        r = 0

        def add_row(
            label: str, widget: ctk.CTkBaseClass, pady: tuple[int, int] | int = 5
        ) -> None:
            nonlocal r
            ctk.CTkLabel(side, text=label, anchor="w").grid(
                row=r, column=0, padx=(8, 6), pady=pady, sticky="w"
            )
            widget.grid(row=r, column=1, padx=(0, 8), pady=pady, sticky="ew")
            r += 1

        add_row(
            "Theme:",
            ctk.CTkSegmentedButton(
                side,
                values=["Dark", "Light"],
                variable=self._theme_var,
                command=self._on_theme_change,
            ),
        )
        add_row("Base URL:", ctk.CTkEntry(side, textvariable=self._base_url_var))
        add_row(
            "API Key:",
            ctk.CTkEntry(side, textvariable=self._api_key_var, show="*"),
            pady=(5, 0),
        )

        self._api_key_hint_label = ctk.CTkLabel(
            side,
            textvariable=self._api_key_hint_var,
            font=ctk.CTkFont(size=11),
            anchor="w",
        )
        self._api_key_hint_label.grid(
            row=r, column=1, padx=(2, 8), pady=(0, 5), sticky="ew"
        )
        r += 1
        self._update_api_key_hint()

        model_box = ctk.CTkFrame(side, fg_color="transparent")
        model_box.grid_columnconfigure(0, weight=1)
        self._model_combo = ctk.CTkComboBox(
            model_box, variable=self._model_var, values=[""]
        )
        self._model_combo.grid(row=0, column=0, padx=(0, 4), sticky="ew")
        self._refresh_btn = ctk.CTkButton(
            model_box, text="↻", width=34, command=self._refresh_models
        )
        self._refresh_btn.grid(row=0, column=1)
        add_row("Model:", model_box)

        add_row(
            "Reasoning Effort:",
            ctk.CTkOptionMenu(
                side,
                variable=self._effort_var,
                values=["none", "low", "medium", "high"],
            ),
        )
        add_row(
            "Target Tokens:",
            ctk.CTkComboBox(side, variable=self._tokens_var, values=TOKEN_PRESETS),
        )
        add_row("Token Ratio:", ctk.CTkEntry(side, textvariable=self._ratio_var))
        add_row("Max Tokens:", ctk.CTkEntry(side, textvariable=self._max_tokens_var))

        hs_box = ctk.CTkFrame(side, fg_color="transparent")
        hs_box.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(
            hs_box, textvariable=self._haystack_var, placeholder_text="(synthetic logs)"
        ).grid(row=0, column=0, padx=(0, 4), sticky="ew")
        ctk.CTkButton(hs_box, text="...", width=34, command=self._browse_haystack).grid(
            row=0, column=1, padx=(0, 2)
        )
        ctk.CTkButton(
            hs_box, text="×", width=28, command=lambda: self._haystack_var.set("")
        ).grid(row=0, column=2)
        add_row("Haystack File:", hs_box)

        add_row("GPU ID:", ctk.CTkEntry(side, textvariable=self._gpu_id_var))
        add_row("Server Log Glob:", ctk.CTkEntry(side, textvariable=self._log_glob_var))

        out_box = ctk.CTkFrame(side, fg_color="transparent")
        out_box.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(
            out_box, textvariable=self._output_var, placeholder_text="(optional JSON)"
        ).grid(row=0, column=0, padx=(0, 4), sticky="ew")
        ctk.CTkButton(out_box, text="...", width=34, command=self._browse_output).grid(
            row=0, column=1
        )
        add_row("Output JSON:", out_box)

        ctk.CTkCheckBox(
            side, text="Live token streaming", variable=self._live_stream_var
        ).grid(row=r, column=0, columnspan=2, padx=8, pady=(10, 4), sticky="w")
        r += 1
        ctk.CTkCheckBox(
            side, text="Display reasoning trace", variable=self._show_reasoning_var
        ).grid(row=r, column=0, columnspan=2, padx=8, pady=(2, 12), sticky="w")
        r += 1

        btn_row = ctk.CTkFrame(side, fg_color="transparent")
        btn_row.grid(row=r, column=0, columnspan=2, padx=8, pady=(4, 6), sticky="ew")
        btn_row.grid_columnconfigure((0, 1), weight=1)
        self._start_btn = ctk.CTkButton(
            btn_row, text="Start Benchmark", command=self._start_run
        )
        self._start_btn.grid(row=0, column=0, padx=(0, 4), sticky="ew")
        self._stop_btn = ctk.CTkButton(
            btn_row,
            text="Stop",
            fg_color="#a83232",
            hover_color="#822424",
            state="disabled",
            command=self._stop_run,
        )
        self._stop_btn.grid(row=0, column=1, padx=(4, 0), sticky="ew")
        r += 1

        ctk.CTkButton(
            side,
            text="View Saved Report / Export CSV...",
            fg_color="transparent",
            border_width=1,
            command=self._open_report_viewer,
        ).grid(row=r, column=0, columnspan=2, padx=8, pady=(4, 8), sticky="ew")

    def _build_main_panel(self) -> None:
        main = ctk.CTkFrame(self)
        main.grid(row=0, column=1, padx=(6, 12), pady=12, sticky="nsew")
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(2, weight=1)

        prog_card = ctk.CTkFrame(main)
        prog_card.grid(row=0, column=0, padx=10, pady=(10, 6), sticky="ew")
        prog_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            prog_card,
            textvariable=self._status_var,
            font=ctk.CTkFont(size=14, weight="bold"),
            anchor="w",
        ).grid(row=0, column=0, padx=12, pady=(10, 2), sticky="ew")

        self._progress_bar = ctk.CTkProgressBar(prog_card)
        self._progress_bar.grid(row=1, column=0, padx=12, pady=6, sticky="ew")
        self._progress_bar.set(0.0)

        ctk.CTkLabel(
            prog_card,
            textvariable=self._telemetry_var,
            font=ctk.CTkFont(family="Consolas", size=12),
            text_color=("#4b5563", "#b0b8c4"),
            anchor="w",
        ).grid(row=2, column=0, padx=12, pady=(2, 10), sticky="ew")

        cards = ctk.CTkFrame(main, fg_color="transparent")
        cards.grid(row=1, column=0, padx=10, pady=4, sticky="ew")
        cards.grid_columnconfigure((0, 1, 2, 3, 4, 5), weight=1)

        card_specs = [
            ("time", "Total Time"),
            ("ttft", "TTFT"),
            ("prefill", "Prefill"),
            ("gen", "Generation"),
            ("vram", "Peak VRAM"),
            ("score", "Score"),
        ]
        self._score_value_label: ctk.CTkLabel | None = None
        for idx, (key, title) in enumerate(card_specs):
            box = ctk.CTkFrame(cards)
            box.grid(row=0, column=idx, padx=3, sticky="nsew")
            ctk.CTkLabel(
                box, text=title, font=ctk.CTkFont(size=11), text_color="#9aa4b2"
            ).pack(padx=6, pady=(6, 0))
            val_lbl = ctk.CTkLabel(
                box,
                textvariable=self._metric_vars[key],
                font=ctk.CTkFont(size=13, weight="bold"),
            )
            val_lbl.pack(padx=6, pady=(2, 8))
            if key == "score":
                self._score_value_label = val_lbl

        tabs = ctk.CTkTabview(main)
        tabs.grid(row=2, column=0, padx=10, pady=(4, 10), sticky="nsew")
        tab_log = tabs.add("Needles & Telemetry Log")
        tab_ans = tabs.add("Model Response")
        tab_think = tabs.add("Reasoning Trace")

        mono = ctk.CTkFont(family="Consolas", size=12)
        for tab, attr in (
            (tab_log, "_log_box"),
            (tab_ans, "_response_box"),
            (tab_think, "_reasoning_box"),
        ):
            tab.grid_columnconfigure(0, weight=1)
            tab.grid_rowconfigure(0, weight=1)
            box = ctk.CTkTextbox(tab, font=mono, wrap="word")
            box.grid(row=0, column=0, padx=6, pady=6, sticky="nsew")
            box.configure(state="disabled")
            setattr(self, attr, box)

    def _append_text(self, box: ctk.CTkTextbox, text: str) -> None:
        box.configure(state="normal")
        box.insert("end", text)
        box.see("end")
        box.configure(state="disabled")

    def _clear_text(self, box: ctk.CTkTextbox) -> None:
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.configure(state="disabled")

    def _browse_haystack(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="Select Custom Haystack Text File",
            filetypes=[("Text files", "*.txt *.log *.md"), ("All files", "*.*")],
        )
        if path:
            self._haystack_var.set(path)

    def _browse_output(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Select Output JSON Report",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if path:
            self._output_var.set(path)

    def _open_report_viewer(self) -> None:
        initial = self._output_var.get().strip() or self._last_report_path
        ReportViewerDialog(self, initial_path=initial)

    def _refresh_models(self) -> None:
        base_url = self._base_url_var.get().strip() or DEFAULT_BASE_URL
        api_key = self._api_key_var.get().strip()
        self._refresh_btn.configure(state="disabled")
        self._status_var.set(f"Fetching models from {base_url}...")

        def worker() -> None:
            try:
                models = list_available_models(base_url, api_key=api_key)
                self._queue.put(_ModelsLoadedMsg(models=models))
            except BenchmarkError as exc:
                self._queue.put(_ModelsErrorMsg(error=str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _build_config(self) -> BenchmarkConfig:
        try:
            tokens = int(self._tokens_var.get().strip())
            ratio = float(self._ratio_var.get().strip())
            max_tok = int(self._max_tokens_var.get().strip())
            gpu_id = int(self._gpu_id_var.get().strip())
        except ValueError as exc:
            raise ValueError(
                "Tokens, ratio, max tokens, and GPU ID must be valid numbers."
            ) from exc

        effort = self._effort_var.get().strip()
        model = self._model_var.get().strip()
        haystack = self._haystack_var.get().strip()
        output = self._output_var.get().strip()

        return BenchmarkConfig(
            target_tokens=tokens,
            token_ratio=ratio,
            model=model or None,
            base_url=self._base_url_var.get().strip() or DEFAULT_BASE_URL,
            api_key=self._api_key_var.get().strip(),
            max_tokens=max_tok,
            reasoning_effort=None if effort in ("", "none") else effort,
            haystack_file=haystack or None,
            gpu_id=gpu_id,
            log_glob=self._log_glob_var.get().strip() or LOG_GLOB,
            output_path=output or None,
        )

    def _start_run(self) -> None:
        if self._is_running:
            return
        try:
            config = self._build_config()
        except ValueError as exc:
            messagebox.showerror("Invalid Configuration", str(exc), parent=self)
            return

        self._is_running = True
        self._cancel_event = threading.Event()
        self._start_btn.configure(state="disabled")
        self._stop_btn.configure(state="normal")
        self._progress_bar.set(0.0)
        self._status_var.set("Preparing haystack...")
        self._telemetry_var.set("Initializing...")

        for var in self._metric_vars.values():
            var.set("—")
        if self._score_value_label:
            self._score_value_label.configure(text_color=["#1f2937", "#dce4ee"])

        for box in (self._log_box, self._response_box, self._reasoning_box):
            self._clear_text(box)

        def worker() -> None:
            try:
                res = run_benchmark(
                    config=config,
                    on_event=self._queue.put,
                    cancel_event=self._cancel_event,
                )
                self._queue.put(_RunFinishedMsg(result=res))
            except BenchmarkCancelledError as exc:
                self._queue.put(_RunErrorMsg(error=str(exc), cancelled=True))
            except BenchmarkError as exc:
                self._queue.put(_RunErrorMsg(error=str(exc), cancelled=False))

        threading.Thread(target=worker, daemon=True).start()

    def _stop_run(self) -> None:
        if self._cancel_event and not self._cancel_event.is_set():
            self._cancel_event.set()
            self._stop_btn.configure(state="disabled")
            self._status_var.set("Stopping benchmark...")

    def _finish_run_ui(self) -> None:
        self._is_running = False
        self._start_btn.configure(state="normal")
        self._stop_btn.configure(state="disabled")

    def _poll_queue(self) -> None:
        try:
            while True:
                item = self._queue.get_nowait()
                self._handle_queue_item(item)
        except queue.Empty:
            pass
        self.after(60, self._poll_queue)

    def _handle_queue_item(self, item: _QueueItem) -> None:
        match item:
            case _ModelsLoadedMsg(models=models):
                self._refresh_btn.configure(state="normal")
                ids = [m.id for m in models]
                self._model_combo.configure(values=ids or [""])
                if ids and not self._model_var.get().strip():
                    self._model_var.set(ids[0])
                self._status_var.set(f"Loaded {len(models)} model(s) from endpoint.")
                for m in models:
                    ctx = f" (ctx: {m.context_length:,})" if m.context_length else ""
                    self._append_text(self._log_box, f"[*] Model: {m.id}{ctx}\n")

            case _ModelsErrorMsg(error=err):
                self._refresh_btn.configure(state="normal")
                self._status_var.set("Model discovery failed.")
                messagebox.showerror("Endpoint Error", err, parent=self)

            case LogMessageEvent(level=level, message=msg):
                prefix = "[!]" if level == "warning" else "[*]"
                self._append_text(self._log_box, f"{prefix} {msg}\n")

            case HaystackGeneratingEvent(
                target_tokens=tok,
                total_words=words,
                token_ratio=ratio,
                haystack_file=hf,
            ):
                src = f"'{hf}'" if hf else "synthetic logs"
                self._append_text(
                    self._log_box,
                    f"[*] Building haystack from {src} (~{tok:,} tok, {words:,} words @ {ratio})...\n",
                )

            case BenchmarkStartedEvent() as ev:
                self._status_var.set(f"Running benchmark on {ev.model}...")
                self._append_text(
                    self._log_box,
                    f"[*] Endpoint: {ev.api_url} | Prompt: {ev.prompt_chars:,} chars\n",
                )
                if ev.baseline_vram:
                    v = ev.baseline_vram
                    self._append_text(
                        self._log_box,
                        f"[*] GPU {v['gpu_id']} baseline VRAM: {v['used_mb']:,.0f} / "
                        f"{v['total_mb']:,.0f} MB ({v['utilization_pct']:.1f}%)\n",
                    )
                self._append_text(self._log_box, "[*] Embedded needles:\n")
                for label, code in ev.secrets.items():
                    self._append_text(self._log_box, f"    • {label}: {code}\n")

            case ProgressTickEvent() as tick:
                elapsed = format_duration(tick.elapsed_sec)
                vram_txt = (
                    f" | VRAM: {tick.current_vram_mb:,.0f} MB"
                    if tick.current_vram_mb is not None
                    else ""
                )
                if tick.phase == "generating":
                    self._status_var.set("Generating response...")
                    self._progress_bar.set(1.0)
                    self._telemetry_var.set(
                        f"Chunks: {tick.stream_chunks:,} | ~{tick.gen_rate_chs:.1f} ch/s | "
                        f"Elapsed: {elapsed}{vram_txt}"
                    )
                elif tick.phase == "prefill_progress" and tick.progress_pct is not None:
                    self._status_var.set(
                        f"Prefilling prompt ({tick.progress_pct * 100:.1f}%)..."
                    )
                    self._progress_bar.set(tick.progress_pct)
                    eta = (
                        format_duration(tick.eta_sec)
                        if tick.eta_sec is not None
                        else "--:--:--"
                    )
                    self._telemetry_var.set(
                        f"{tick.n_tokens:,}/{tick.total_tokens_est:,} tok | "
                        f"{tick.prefill_tps or 0:.1f} t/s | Elapsed: {elapsed} | ETA: {eta}{vram_txt}"
                    )
                else:
                    self._status_var.set(
                        "Prefilling prompt (waiting for server progress)..."
                    )
                    self._telemetry_var.set(
                        f"Est. ~{tick.total_tokens_est:,} tok | Elapsed: {elapsed}{vram_txt}"
                    )

            case StreamDeltaEvent(content_delta=c_delta, reasoning_delta=r_delta):
                if self._live_stream_var.get():
                    if r_delta and self._show_reasoning_var.get():
                        self._append_text(self._reasoning_box, r_delta)
                    if c_delta:
                        self._append_text(self._response_box, c_delta)

            case _RunFinishedMsg(result=res):
                self._finish_run_ui()
                self._apply_final_result(res)

            case _RunErrorMsg(error=err, cancelled=cancelled):
                self._finish_run_ui()
                self._status_var.set(
                    "Cancelled by user." if cancelled else "Benchmark failed."
                )
                self._append_text(self._log_box, f"\n[!] {err}\n")
                if not cancelled:
                    messagebox.showerror("Benchmark Error", err, parent=self)

    def _apply_final_result(self, res: BenchmarkResult) -> None:
        r = res.report
        self._progress_bar.set(1.0)
        self._status_var.set(f"Completed — Score: {r['score']} needles retrieved.")

        self._metric_vars["time"].set(f"{r['elapsed_sec']:.1f} s")
        self._metric_vars["ttft"].set(
            f"{r['ttft_sec']:.2f} s" if r.get("ttft_sec") is not None else "—"
        )
        self._metric_vars["prefill"].set(
            f"{r['prefill_tps']:.1f} t/s" if r.get("prefill_tps") else "—"
        )
        self._metric_vars["gen"].set(
            f"{r['generation_tps']:.2f} t/s" if r.get("generation_tps") else "—"
        )
        vram = r.get("vram")
        self._metric_vars["vram"].set(
            f"{vram['peak_used_mb']:,.0f}M (+{vram['delta_mb']:,.0f}M)" if vram else "—"
        )
        self._metric_vars["score"].set(r["score"])

        if self._score_value_label:
            passed, total = r["passed_count"], r["total_needles"]
            color = (
                "#2ecc71"
                if passed == total
                else ("#f39c12" if passed > 0 else "#e74c3c")
            )
            self._score_value_label.configure(text_color=color)

        for warn in res.warnings:
            self._append_text(self._log_box, f"[!] WARNING: {warn}\n")

        self._append_text(self._log_box, "\n=== NEEDLE VERIFICATION ===\n")
        for label, info in r["needles"].items():
            tag = "[PASS]" if info["found"] else "[FAIL]"
            val = info["expected"] if info["found"] else f"expected {info['expected']}"
            self._append_text(self._log_box, f"  {tag} {label}: {val}\n")

        if res.saved_total_runs is not None and self._output_var.get().strip():
            self._last_report_path = self._output_var.get().strip()
            self._append_text(
                self._log_box,
                f"\n[*] Saved to {self._last_report_path} (total runs: {res.saved_total_runs})\n",
            )

        self._clear_text(self._response_box)
        self._append_text(self._response_box, r.get("answer") or "<EMPTY>")

        self._clear_text(self._reasoning_box)
        if r.get("reasoning"):
            if self._show_reasoning_var.get():
                self._append_text(self._reasoning_box, r["reasoning"])
            else:
                self._append_text(
                    self._reasoning_box,
                    f"({len(r['reasoning']):,} chars hidden — enable 'Display reasoning trace' to view)",
                )

    def _on_close(self) -> None:
        if self._cancel_event:
            self._cancel_event.set()
        self.destroy()


def launch_gui(initial_config: BenchmarkConfig | None = None) -> None:
    """Entry point invoked by CLI when -g/--gui is passed."""
    app = NiahBenchmarkApp(initial_config=initial_config)
    app.mainloop()
