from tkinter import filedialog, messagebox

import customtkinter as ctk

from niah_benchmark.models import ConfigurationError
from niah_benchmark.reporting import (
    format_report_csv,
    format_report_table,
    load_report_records,
)


class ReportViewerDialog(ctk.CTkToplevel):
    """Modal dialog for inspecting saved JSON benchmark reports and exporting CSV."""

    def __init__(self, master: ctk.CTk, initial_path: str | None = None) -> None:
        super().__init__(master)
        self.title("NIAH Benchmark — Saved Report Viewer")
        self.geometry("920x540")
        self.transient(master)

        self._records: list[dict] = []
        self._path_var = ctk.StringVar(value=initial_path or "")

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        top_bar = ctk.CTkFrame(self)
        top_bar.grid(row=0, column=0, padx=12, pady=(12, 6), sticky="ew")
        top_bar.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(top_bar, text="JSON Report:").grid(
            row=0, column=0, padx=(10, 6), pady=8
        )
        ctk.CTkEntry(top_bar, textvariable=self._path_var).grid(
            row=0, column=1, padx=4, pady=8, sticky="ew"
        )
        ctk.CTkButton(
            top_bar, text="Open...", width=85, command=self._browse_open
        ).grid(row=0, column=2, padx=4, pady=8)
        ctk.CTkButton(
            top_bar, text="Reload", width=80, command=self._load_current
        ).grid(row=0, column=3, padx=4, pady=8)
        ctk.CTkButton(
            top_bar, text="Export CSV...", width=105, command=self._export_csv
        ).grid(row=0, column=4, padx=(4, 10), pady=8)

        self._textbox = ctk.CTkTextbox(
            self, font=ctk.CTkFont(family="Consolas", size=12)
        )
        self._textbox.grid(row=1, column=0, padx=12, pady=(4, 12), sticky="nsew")
        self._textbox.configure(state="disabled")

        if initial_path:
            self.after(50, self._load_current)

    def _set_text(self, content: str) -> None:
        self._textbox.configure(state="normal")
        self._textbox.delete("1.0", "end")
        self._textbox.insert("1.0", content)
        self._textbox.configure(state="disabled")

    def _browse_open(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="Select Benchmark JSON Report",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if path:
            self._path_var.set(path)
            self._load_current()

    def _load_current(self) -> None:
        path = self._path_var.get().strip()
        if not path:
            return
        try:
            self._records = load_report_records(path)
            table_str = format_report_table(self._records, source_label=path)
            self._set_text(table_str)
        except ConfigurationError as exc:
            messagebox.showerror("Report Error", str(exc), parent=self)

    def _export_csv(self) -> None:
        if not self._records:
            messagebox.showinfo(
                "Nothing to Export", "Load a valid report first.", parent=self
            )
            return
        save_path = filedialog.asksaveasfilename(
            parent=self,
            title="Export Report to CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not save_path:
            return
        csv_text = format_report_csv(self._records)
        with open(save_path, "w", encoding="utf-8", newline="") as f:
            f.write(csv_text)
        messagebox.showinfo("Exported", f"CSV saved to:\n{save_path}", parent=self)
