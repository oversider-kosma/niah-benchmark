"""Unit tests for niah_benchmark.gui.app state and configuration logic."""

import pytest
from niah_benchmark.events import BenchmarkStartedEvent
from niah_benchmark.models import BenchmarkConfig, BenchmarkResult

tk = pytest.importorskip("tkinter")
ctk = pytest.importorskip("customtkinter")

from niah_benchmark.gui.app import NiahBenchmarkApp, _RunFinishedMsg  # noqa: E402


@pytest.fixture
def gui_app(monkeypatch):
    """Creates a hidden NiahBenchmarkApp instance, skipping if no display is available."""
    monkeypatch.setenv("NIAH_API_KEY", "sk-env-default")
    # Prevent CustomTkinter from flashing the window on screen during tests
    monkeypatch.setattr(ctk.CTk, "deiconify", lambda self: None)

    try:
        app = NiahBenchmarkApp(
            initial_config=BenchmarkConfig(
                target_tokens=16384,
                model="test-gguf",
                reasoning_effort="medium",
                base_url="http://localhost:9999",
            )
        )
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable in test environment: {exc}")

    app.withdraw()
    yield app
    app.update_idletasks()
    app.destroy()


class TestNiahBenchmarkApp:
    def test_prefills_from_initial_config_and_env(self, gui_app):
        assert gui_app._tokens_var.get() == "16384"
        assert gui_app._model_var.get() == "test-gguf"
        assert gui_app._effort_var.get() == "medium"
        assert gui_app._base_url_var.get() == "http://localhost:9999"
        assert gui_app._api_key_var.get() == "sk-env-default"
        assert "Authenticated" in gui_app._api_key_hint_var.get()

    def test_clearing_api_key_updates_hint_and_builds_empty_key(self, gui_app):
        gui_app._api_key_var.set("")
        assert "not authenticated" in gui_app._api_key_hint_var.get().lower()

        cfg = gui_app._build_config()
        assert cfg.api_key == ""
        assert cfg.target_tokens == 16384
        assert cfg.reasoning_effort == "medium"

    def test_build_config_invalid_number_raises_value_error(self, gui_app):
        gui_app._tokens_var.set("not-an-int")
        with pytest.raises(ValueError, match="valid numbers"):
            gui_app._build_config()

    def test_queue_item_updates_metrics_on_completion(self, gui_app):
        gui_app._handle_queue_item(
            BenchmarkStartedEvent(
                model="test-gguf",
                reasoning_effort=None,
                api_url="http://localhost:9999/v1/chat/completions",
                prompt_chars=1000,
                secrets={"ALPHA (start, 2%)": "ALPHA-123456"},
                baseline_vram=None,
            )
        )
        result = BenchmarkResult(
            report={
                "elapsed_sec": 5.0,
                "ttft_sec": 1.2,
                "prefill_tps": 500.0,
                "generation_tps": 25.0,
                "vram": None,
                "score": "1/1",
                "passed_count": 1,
                "total_needles": 1,
                "needles": {
                    "ALPHA (start, 2%)": {"expected": "ALPHA-123456", "found": True}
                },
                "answer": "ALPHA-123456",
                "reasoning": None,
            }
        )
        gui_app._handle_queue_item(_RunFinishedMsg(result=result))
        assert gui_app._metric_vars["score"].get() == "1/1"
        assert gui_app._metric_vars["ttft"].get() == "1.20 s"
