from dataclasses import dataclass, field
from typing import Any

from niah_benchmark.defaults import (
    DEFAULT_BASE_URL,
    DEFAULT_TOKEN_RATIO,
    DEFAULT_TOKENS,
    LOG_GLOB,
)


class BenchmarkError(Exception):
    """Benchmark core base exception."""


class ConfigurationError(BenchmarkError):
    """Input parameter error (invalid ratio, missing file, etc.)."""


class ServerConnectionError(BenchmarkError):
    """Network error or incorrect response from the LLM server."""


class BenchmarkCancelledError(BenchmarkError):
    """The run was interrupted by the user (Ctrl+C in the CLI or the Stop button in the GUI)."""


@dataclass(slots=True)
class BenchmarkConfig:
    target_tokens: int = DEFAULT_TOKENS
    token_ratio: float = DEFAULT_TOKEN_RATIO
    model: str | None = None
    base_url: str = DEFAULT_BASE_URL
    api_key: str | None = None
    max_tokens: int = 2048
    reasoning_effort: str | None = None
    haystack_file: str | None = None
    gpu_id: int = 0
    log_glob: str = LOG_GLOB
    output_path: str | None = None


@dataclass(slots=True)
class ModelInfo:
    id: str
    context_length: int | None = None


@dataclass(slots=True)
class BenchmarkResult:
    report: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    saved_total_runs: int | None = None
