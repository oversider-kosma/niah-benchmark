from dataclasses import dataclass
from typing import Any, Literal


@dataclass(slots=True)
class LogMessageEvent:
    level: Literal["info", "warning", "error"]
    message: str


@dataclass(slots=True)
class HaystackGeneratingEvent:
    target_tokens: int
    total_words: int
    token_ratio: float
    haystack_file: str | None = None


@dataclass(slots=True)
class BenchmarkStartedEvent:
    model: str
    reasoning_effort: str | None
    api_url: str
    prompt_chars: int
    secrets: dict[str, str]
    baseline_vram: dict[str, Any] | None


@dataclass(slots=True)
class ProgressTickEvent:
    phase: Literal["prefill_init", "prefill_progress", "generating"]
    elapsed_sec: float
    total_tokens_est: int
    progress_pct: float | None = None
    n_tokens: int | None = None
    prefill_tps: float | None = None
    eta_sec: float | None = None
    stream_chunks: int = 0
    gen_rate_chs: float = 0.0
    current_vram_mb: float | None = None


@dataclass(slots=True)
class StreamDeltaEvent:
    content_delta: str = ""
    reasoning_delta: str = ""


BenchmarkEvent = (
    LogMessageEvent
    | HaystackGeneratingEvent
    | BenchmarkStartedEvent
    | ProgressTickEvent
    | StreamDeltaEvent
)
