"""Integration tests against a live OpenAI-compatible server.

Gated by tests/integration/conftest.py: every test here is skipped unless
run with --run-integration AND --base-url=<URL>. The API key is resolved
(--api-key -> NIAH_API_KEY -> OPENAI_API_KEY) and exported by the gate
fixture, so client code picks it up via utils.get_api_key().
"""

import json
import os
import subprocess
import sys
import time

import pytest

from niah_benchmark.client import execute_chat_completion, list_available_models
from niah_benchmark.telemetry import BenchmarkMetrics
from niah_benchmark.utils import get_api_key

pytestmark = pytest.mark.integration

CLI_TIMEOUT_SEC = 900


def _auth_headers() -> dict:
    headers = {"Content-Type": "application/json"}
    key = get_api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def test_list_models(base_url, capsys):
    """In-process: the endpoint exposes a non-empty model list."""
    list_available_models(base_url)

    out = capsys.readouterr().out
    assert "empty model list" not in out
    # Rendered entries look like "  • <model-id>..."
    bullets = [line for line in out.splitlines() if line.strip().startswith("•")]
    assert bullets, f"no models rendered; output was:\n{out}"


def test_chat_completion_small(base_url):
    """In-process: a tiny streaming completion succeeds and records TTFT."""
    metrics = BenchmarkMetrics(start_time=time.time())

    data = execute_chat_completion(
        f"{base_url}/v1/chat/completions",
        headers=_auth_headers(),
        base_payload={
            "messages": [{"role": "user", "content": "Скажи ok"}],
            "max_tokens": 16,
            "temperature": 0.0,
        },
        metrics=metrics,
    )

    choice = data["choices"][0]
    message = choice["message"]
    answer = (message.get("content") or "") + (message.get("reasoning_content") or "")
    assert answer.strip(), "server returned an empty answer"
    assert metrics.first_token_time is not None
    assert metrics.stream_chunks > 0 or choice.get("finish_reason") is not None


def test_cli_end_to_end(base_url, tmp_path):
    """End-to-end: the CLI runs a small benchmark and writes a JSON report.

    Needle score is intentionally NOT asserted (LLM output is flaky);
    we only verify the plumbing: exit code, report file, schema.
    """
    report_path = tmp_path / "report.json"

    env = dict(os.environ)
    # The gate fixture already exported the resolved key via monkeypatch.setenv,
    # so it is present in os.environ if one exists at all.

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "niah_benchmark.cli",
            "-u",
            base_url,
            "-t",
            "512",
            "-o",
            str(report_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=CLI_TIMEOUT_SEC,
    )

    assert proc.returncode == 0, (
        f"CLI failed with code {proc.returncode}\n"
        f"--- stdout (tail) ---\n{proc.stdout[-3000:]}\n"
        f"--- stderr (tail) ---\n{proc.stderr[-3000:]}"
    )

    assert report_path.is_file(), "report file was not created"
    records = json.loads(report_path.read_text(encoding="utf-8"))
    assert isinstance(records, list)
    assert len(records) == 1

    record = records[0]
    for key in ("timestamp", "model", "score"):
        assert key in record, f"report record missing key '{key}'"
    assert record["target_tokens"] == 512