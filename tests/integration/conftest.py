"""Skip gate and API-key resolution for integration tests.

Integration tests only run when BOTH --run-integration and --base-url are
passed; otherwise every test in this directory is skipped with a hint.
"""

import os

import pytest

SKIP_MESSAGE = (
    "Integration tests skipped: requires --run-integration and --base-url=<URL>.\n"
    "Example: pytest -m integration --run-integration "
    "--base-url=http://localhost:8888 [--api-key=sk-...]"
)


@pytest.fixture(autouse=True)
def integration_gate(request, monkeypatch):
    """Skip unless --run-integration and --base-url are both provided.

    Resolves the API key (--api-key -> NIAH_API_KEY -> OPENAI_API_KEY) and
    exports it via monkeypatch so that utils.get_api_key() picks it up.
    If no key is found anywhere, the call stays unauthenticated (the normal
    behavior of client.py when no key is configured).
    """
    config = request.config
    if not config.getoption("--run-integration") or not config.getoption("--base-url"):
        pytest.skip(SKIP_MESSAGE)

    key = (
        config.getoption("--api-key")
        or os.getenv("NIAH_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )
    if key:
        monkeypatch.setenv("NIAH_API_KEY", key.strip())


@pytest.fixture
def base_url(request) -> str:
    """Base URL of the live server, normalized (no trailing slash)."""
    return request.config.getoption("--base-url").rstrip("/")