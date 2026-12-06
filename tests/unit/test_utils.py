"""Unit tests for niah_benchmark.utils."""

import os
import time
import tomllib
from pathlib import Path

import pytest
from importlib.metadata import PackageNotFoundError

from niah_benchmark import utils
from niah_benchmark.utils import (
    format_duration,
    get_api_key,
    get_latest_log_file,
    get_version,
)


# ---------------------------------------------------------------------------
# get_api_key
# ---------------------------------------------------------------------------


class TestGetApiKey:
    def test_prefers_niah_key_over_openai_key(self, monkeypatch):
        monkeypatch.setenv("NIAH_API_KEY", "niah-key")
        monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
        assert get_api_key() == "niah-key"

    def test_falls_back_to_openai_key(self, monkeypatch):
        monkeypatch.delenv("NIAH_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
        assert get_api_key() == "openai-key"

    def test_empty_niah_key_falls_back_to_openai_key(self, monkeypatch):
        monkeypatch.setenv("NIAH_API_KEY", "")
        monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
        assert get_api_key() == "openai-key"

    def test_strips_whitespace(self, monkeypatch):
        monkeypatch.setenv("NIAH_API_KEY", "  sk-  123  ")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        assert get_api_key() == "sk-  123"

    def test_no_keys_returns_empty_string(self, monkeypatch):
        monkeypatch.delenv("NIAH_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        assert get_api_key() == ""

    def test_whitespace_only_keys_returns_empty_string(self, monkeypatch):
        monkeypatch.setenv("NIAH_API_KEY", "   ")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        assert get_api_key() == ""


# ---------------------------------------------------------------------------
# get_version
# ---------------------------------------------------------------------------


def _pyproject_version() -> str:
    """Reads project.version from the repo's pyproject.toml — the very file
    get_version() parses — so a version bump never breaks the assertions."""
    path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    with open(path, "rb") as f:
        return tomllib.load(f)["project"]["version"]


class TestGetVersion:
    def test_reads_real_pyproject_toml(self):
        assert get_version() == _pyproject_version()

    def test_falls_back_to_package_metadata(self, monkeypatch):
        calls = []

        def _fake_version(name):
            calls.append(name)
            return "9.9.9"

        monkeypatch.setattr(utils, "pkg_version", _fake_version)
        # Force the pyproject branch to be skipped.
        monkeypatch.setattr(utils, "Path", _FakePathFactory(is_file=False))
        assert get_version() == "9.9.9"
        assert calls == ["niah-benchmark"]

    def test_package_not_found_returns_dev_placeholder(self, monkeypatch):
        def _raise(name):
            raise PackageNotFoundError(name)

        monkeypatch.setattr(utils, "pkg_version", _raise)
        monkeypatch.setattr(utils, "Path", _FakePathFactory(is_file=False))
        assert get_version() == "0.0.0-dev"

    def test_unreadable_pyproject_falls_back(self, monkeypatch):
        # is_file() says True, but open() fails -> suppressed -> fallback.
        monkeypatch.setattr(utils, "pkg_version", lambda name: "1.2.3")
        monkeypatch.setattr(utils, "Path", _FakePathFactory(is_file=True))
        assert get_version() == "1.2.3"


class _FakePathObj:
    """Mimics the pathlib.Path usage inside utils.get_version."""

    def __init__(self, is_file):
        self._is_file = is_file

    def resolve(self):
        return self

    @property
    def parents(self):
        # get_version() indexes parents[2].
        return [self, self, self]

    def __truediv__(self, other):
        return self

    def is_file(self):
        return self._is_file


def _FakePathFactory(is_file):
    """Stands in for pathlib.Path inside utils.get_version."""

    def _factory(*args, **kwargs):
        return _FakePathObj(is_file)

    return _factory


# ---------------------------------------------------------------------------
# get_latest_log_file
# ---------------------------------------------------------------------------


class TestGetLatestLogFile:
    def test_returns_none_for_empty_glob(self, tmp_path):
        pattern = str(tmp_path / "*.log")
        assert get_latest_log_file(pattern) is None

    def test_returns_most_recent_by_mtime(self, tmp_path):
        old = tmp_path / "old.log"
        new = tmp_path / "new.log"
        mid = tmp_path / "mid.log"
        for f in (old, new, mid):
            f.write_text("x")

        base = time.time()
        os.utime(old, (base - 300, base - 300))
        os.utime(mid, (base - 200, base - 200))
        os.utime(new, (base - 100, base - 100))

        assert get_latest_log_file(str(tmp_path / "*.log")) == str(new)

    def test_ignores_non_matching_files(self, tmp_path):
        (tmp_path / "server.log").write_text("x")
        (tmp_path / "notes.txt").write_text("x")
        assert get_latest_log_file(str(tmp_path / "*.log")) == str(
            tmp_path / "server.log"
        )


# ---------------------------------------------------------------------------
# format_duration
# ---------------------------------------------------------------------------


class TestFormatDuration:
    @pytest.mark.parametrize("seconds", [0, -1, -3600.5])
    def test_non_positive_returns_placeholder(self, seconds):
        assert format_duration(seconds) == "--:--:--"

    def test_more_than_seven_days_returns_placeholder(self):
        assert format_duration(86400 * 7 + 1) == "--:--:--"

    def test_exactly_seven_days_is_formatted(self):
        # 604800 s == 168 hours; boundary value is still formatted.
        assert format_duration(86400 * 7) == "168:00:00"

    def test_formats_hms(self):
        assert format_duration(3661) == "01:01:01"
        assert format_duration(59) == "00:00:59"
        assert format_duration(3600) == "01:00:00"
        assert format_duration(61) == "00:01:01"

    def test_truncates_fractional_seconds(self):
        assert format_duration(61.9) == "00:01:01"