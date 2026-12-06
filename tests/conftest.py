"""Global pytest configuration for the niah-benchmark test suite.

Registers CLI options used by the integration tests (see
tests/integration/conftest.py for the skip gate):

    --base-url=URL       endpoint under test (analog of the CLI -u flag)
    --api-key=KEY        override for the API key (env fallback: NIAH_API_KEY,
                         then OPENAI_API_KEY)
    --run-integration    required flag to actually run integration tests
"""


def pytest_addoption(parser):
    group = parser.getgroup(
        "niah-integration",
        "integration testing against a live OpenAI-compatible server",
    )
    group.addoption(
        "--base-url",
        action="store",
        default=None,
        metavar="URL",
        help="Base URL of the live server under test, e.g. http://localhost:8888",
    )
    group.addoption(
        "--api-key",
        action="store",
        default=None,
        metavar="KEY",
        help="API key for the live server (falls back to NIAH_API_KEY / OPENAI_API_KEY env vars)",
    )
    group.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Enable integration tests (they are skipped without this flag and --base-url)",
    )