"""Unit tests for niah_benchmark.haystack."""

import random
import re
from pathlib import Path

import pytest
from niah_benchmark.defaults import NEEDLE_POSITIONS
from niah_benchmark.events import HaystackGeneratingEvent
from niah_benchmark.haystack import (
    _load_external_haystack_chunks,
    generate_multi_needle_haystack,
)
from niah_benchmark.models import ConfigurationError

CODE_RE = re.compile(r"^(ALPHA|BETA|GAMMA|DELTA)-\d{6}$")
NEEDLE_MARKERS = {
    "ALPHA": "[CRITICAL RECORD - SECTOR ALPHA]",
    "BETA": "[CRITICAL RECORD - SECTOR BETA]",
    "GAMMA": "[CRITICAL RECORD - SECTOR GAMMA]",
    "DELTA": "[CRITICAL RECORD - SECTOR DELTA]",
}


@pytest.fixture(autouse=True)
def _fixed_seed():
    random.seed(12345)


def _assert_secrets_well_formed(secrets: dict):
    assert set(secrets) == set(NEEDLE_POSITIONS)
    codes = list(secrets.values())
    assert all(CODE_RE.match(code) for code in codes)
    assert len(set(codes)) == len(codes), "needle codes must be unique"


class TestSyntheticHaystack:
    def test_basic_structure_needles_and_event(self):
        events = []
        text, secrets = generate_multi_needle_haystack(
            target_tokens=2000, on_event=events.append
        )

        _assert_secrets_well_formed(secrets)
        for label, code in secrets.items():
            sector = label.split()[0]
            assert NEEDLE_MARKERS[sector] in text
            assert code in text

        assert len(events) == 1
        assert isinstance(events[0], HaystackGeneratingEvent)
        assert events[0].target_tokens == 2000
        assert events[0].haystack_file is None

    def test_needle_positions_match_ratios(self):
        text, _ = generate_multi_needle_haystack(target_tokens=8000)
        lines = text.split("\n")
        total = len(lines)
        assert total > 50

        for label, ratio in NEEDLE_POSITIONS.items():
            sector = label.split()[0]
            idx = next(
                i for i, line in enumerate(lines) if NEEDLE_MARKERS[sector] in line
            )
            assert abs((idx / total) - ratio) < 0.15

    def test_edge_zero_tokens_still_produces_needles(self):
        text, secrets = generate_multi_needle_haystack(target_tokens=0)
        _assert_secrets_well_formed(secrets)
        for code in secrets.values():
            assert code in text


class TestExternalHaystack:
    def _write(self, tmp_path, words, name="haystack.txt"):
        path = tmp_path / name
        path.write_text(" ".join(words), encoding="utf-8")
        return str(path)

    def test_truncates_and_repeats_to_target_words(self, tmp_path):
        short_path = Path(self._write(tmp_path, [f"w{i}" for i in range(10)]))
        chunks = _load_external_haystack_chunks(short_path, total_words=100)
        joined = " ".join(chunks).split()
        assert len(joined) == 100
        assert joined[50] == joined[0]

    def test_empty_or_whitespace_file_raises_configuration_error(self, tmp_path):
        empty_path = Path(self._write(tmp_path, []))
        with pytest.raises(ConfigurationError, match="is empty"):
            _load_external_haystack_chunks(empty_path, total_words=10)

        blank_path = tmp_path / "blank.txt"
        blank_path.write_text("   \n\t  ", encoding="utf-8")
        with pytest.raises(ConfigurationError):
            _load_external_haystack_chunks(blank_path, total_words=10)

    def test_generate_with_external_file(self, tmp_path):
        path = self._write(tmp_path, [f"word{i}" for i in range(2000)])
        events = []
        text, secrets = generate_multi_needle_haystack(
            target_tokens=1000,
            token_ratio=0.8,
            haystack_file=path,
            on_event=events.append,
        )
        _assert_secrets_well_formed(secrets)
        assert len(text.split()) >= 800
        assert events[0].haystack_file == path
