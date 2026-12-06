"""Unit tests for niah_benchmark.haystack."""

import random
import re

import pytest

from niah_benchmark.defaults import NEEDLE_POSITIONS
from niah_benchmark.haystack import (
    _load_external_haystack_chunks,
    generate_multi_needle_haystack,
)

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


# ---------------------------------------------------------------------------
# Synthetic haystack
# ---------------------------------------------------------------------------


class TestSyntheticHaystack:
    def test_basic_structure_and_needles(self, capsys):
        text, secrets = generate_multi_needle_haystack(target_tokens=2000)

        _assert_secrets_well_formed(secrets)

        # Every needle line and code must be present in the text.
        for label, code in secrets.items():
            sector = label.split()[0]
            assert NEEDLE_MARKERS[sector] in text
            assert code in text

        # Progress message is printed.
        assert "Generating synthetic log haystack" in capsys.readouterr().out

    def test_needle_positions_match_ratios(self):
        target_tokens = 8000
        text, secrets = generate_multi_needle_haystack(target_tokens=target_tokens)

        lines = text.split("\n")
        total = len(lines)
        assert total > 50, "large target should produce many haystack lines"

        for label, ratio in NEEDLE_POSITIONS.items():
            sector = label.split()[0]
            idx = next(
                i for i, line in enumerate(lines) if NEEDLE_MARKERS[sector] in line
            )
            position = idx / total
            # Needle insertion shifts indices a bit; allow generous tolerance.
            assert abs(position - ratio) < 0.15, (
                f"{sector}: expected ~{ratio:.0%}, got {position:.1%}"
            )

    def test_word_count_approximates_target(self):
        target_tokens = 1000
        token_ratio = 0.8
        text, _ = generate_multi_needle_haystack(target_tokens, token_ratio)

        words = len(text.split())
        target_words = int(target_tokens * token_ratio)
        # Synthetic logs are budgeted in BPE token-equivalents (~4.5 chars per
        # word-equivalent), and each line's punctuation-heavy prefix tokenizes
        # much denser than plain words, so the REAL word count lands around
        # ~40% of the nominal budget while prompt tokens track target_tokens
        # (see the calibration in _generate_synthetic_log_lines).
        assert target_words * 0.3 <= words < target_words * 2 + 200

    def test_edge_zero_tokens_still_produces_needles(self):
        text, secrets = generate_multi_needle_haystack(target_tokens=0)
        _assert_secrets_well_formed(secrets)
        assert text.strip()
        for code in secrets.values():
            assert code in text

    def test_codes_are_unique_across_runs_with_different_seeds(self):
        random.seed(1)
        _, first = generate_multi_needle_haystack(100)
        random.seed(999)
        _, second = generate_multi_needle_haystack(100)
        # Overlap of all 4 codes across independent seeds is astronomically
        # unlikely; allow at most one accidental collision.
        overlap = set(first.values()) & set(second.values())
        assert len(overlap) <= 1


# ---------------------------------------------------------------------------
# External haystack file
# ---------------------------------------------------------------------------


class TestExternalHaystack:
    def _write(self, tmp_path, words, name="haystack.txt"):
        path = tmp_path / name
        path.write_text(" ".join(words), encoding="utf-8")
        return str(path)

    def test_truncates_long_file_to_target_words(self, tmp_path):
        words = [f"w{i}" for i in range(500)]
        path = self._write(tmp_path, words)

        chunks = _load_external_haystack_chunks(
            __import__("pathlib").Path(path), total_words=100
        )
        joined = " ".join(chunks)
        assert len(joined.split()) == 100
        assert joined.split()[:5] == words[:5]

    def test_repeats_short_file(self, tmp_path):
        words = [f"w{i}" for i in range(10)]
        path = self._write(tmp_path, words)

        from pathlib import Path

        chunks = _load_external_haystack_chunks(Path(path), total_words=100)
        joined = " ".join(chunks).split()
        assert len(joined) == 100
        # Repeated content: word 50 should equal word 0 (10-word cycle).
        assert joined[50] == joined[0]

    def test_empty_file_raises_value_error(self, tmp_path):
        path = self._write(tmp_path, [])
        from pathlib import Path

        with pytest.raises(ValueError, match="is empty"):
            _load_external_haystack_chunks(Path(path), total_words=10)

    def test_whitespace_only_file_raises_value_error(self, tmp_path):
        path = tmp_path / "blank.txt"
        path.write_text("   \n\t  ", encoding="utf-8")
        from pathlib import Path

        with pytest.raises(ValueError):
            _load_external_haystack_chunks(Path(path), total_words=10)

    def test_groups_into_15_word_lines(self, tmp_path):
        words = [f"w{i}" for i in range(100)]
        path = self._write(tmp_path, words)
        from pathlib import Path

        chunks = _load_external_haystack_chunks(Path(path), total_words=100)
        assert all(len(c.split()) == 15 for c in chunks[:-1])
        assert len(chunks[-1].split()) == 10
        assert len(chunks) == 7

    def test_generate_with_external_file(self, tmp_path, capsys):
        words = [f"word{i}" for i in range(2000)]
        path = self._write(tmp_path, words)

        text, secrets = generate_multi_needle_haystack(
            target_tokens=1000, token_ratio=0.8, haystack_file=path
        )
        _assert_secrets_well_formed(secrets)

        # Body text should cover ~1000 * 0.8 = 800 words (needles add a few).
        assert len(text.split()) >= 800
        assert "Loading haystack from" in capsys.readouterr().out

        # All four needles embedded.
        for label, code in secrets.items():
            sector = label.split()[0]
            assert NEEDLE_MARKERS[sector] in text
            assert code in text