import random
from collections import defaultdict
from pathlib import Path

from niah_benchmark.defaults import (
    DEFAULT_TOKEN_RATIO,
    HAYSTACK_DISTRACTOR_SECTORS,
    HAYSTACK_FILLER_WORDS,
    HAYSTACK_LOG_LEVELS,
    HAYSTACK_SERVICES,
    NEEDLE_POSITIONS,
)


def _generate_synthetic_log_lines(total_words: int) -> list[str]:
    """Builds realistic pseudo-log lines calibrated for BPE punctuation density."""
    lines: list[str] = []
    # Timestamps, brackets, and hex IDs tokenize ~3x denser than plain words (~3.6 chars/token),
    # so we budget by effective word-equivalents (1 word-equiv ~= 4.5 chars) to match target_tokens.
    effective_words = 0
    step = 0

    while effective_words < total_words:
        step += 1
        hour = (step // 3600) % 24
        minute = (step // 60) % 60
        second = step % 60
        ms = random.randint(0, 999)
        ts = f"2026-12-06T{hour:02d}:{minute:02d}:{second:02d}.{ms:03d}Z"

        level = random.choice(HAYSTACK_LOG_LEVELS)
        service = random.choice(HAYSTACK_SERVICES)

        if step % 17 == 0:
            fake_sector = random.choice(HAYSTACK_DISTRACTOR_SECTORS)
            ref_id = random.randint(100000, 999999)
            msg = (
                f"[{ts}] [{level}] [{service}] [ROUTINE CHECK - SECTOR {fake_sector}]: "
                f"Telemetry verified for sector {fake_sector}, trace-ref={ref_id}."
            )
        else:
            phrase_len = random.randint(10, 18)
            phrase = " ".join(random.choices(HAYSTACK_FILLER_WORDS, k=phrase_len))
            req_id = f"{random.randint(0, 0xFFFFFF):06x}"
            msg = f'[{ts}] [{level}] [{service}] req={req_id} msg="{phrase}"'

        lines.append(msg)
        # Count punctuation-heavy log prefixes accurately (~4.5 chars per word-equivalent)
        effective_words += max(len(msg.split()), len(msg) // 4)

    return lines


def _load_external_haystack_chunks(file_path: Path, total_words: int) -> list[str]:
    """Reads text from an external file, repeating or truncating to match total_words."""
    text = file_path.read_text(encoding="utf-8", errors="replace")
    words = text.split()
    if not words:
        raise ValueError(f"Haystack file '{file_path}' is empty.")

    if len(words) < total_words:
        repeats = (total_words // len(words)) + 1
        words = (words * repeats)[:total_words]
    else:
        words = words[:total_words]

    # Group into 15-word lines so needle insertion granularity stays uniform
    return [" ".join(words[i : i + 15]) for i in range(0, len(words), 15)]


def generate_multi_needle_haystack(
    target_tokens: int,
    token_ratio: float = DEFAULT_TOKEN_RATIO,
    haystack_file: str | None = None,
) -> tuple[str, dict[str, str]]:
    """Generates or loads haystack text with 4 needles embedded at specific depths."""
    total_words = max(1, int(target_tokens * token_ratio))

    if haystack_file:
        path = Path(haystack_file)
        print(
            f"[*] Loading haystack from '{path}' (~{target_tokens:,} target tokens, "
            f"{total_words:,} words @ ratio={token_ratio})..."
        )
        base_lines = _load_external_haystack_chunks(path, total_words)
    else:
        print(
            f"[*] Generating synthetic log haystack (~{target_tokens:,} target tokens, "
            f"{total_words:,} words @ ratio={token_ratio})..."
        )
        base_lines = _generate_synthetic_log_lines(total_words)

    secrets: dict[str, str] = {}
    insert_map: dict[int, list[str]] = defaultdict(list)
    total_lines = max(1, len(base_lines))

    for label, ratio in NEEDLE_POSITIONS.items():
        sector_name = label.split()[0]
        code = f"{sector_name}-{random.randint(100000, 999999)}"
        secrets[label] = code

        line_idx = min(total_lines - 1, int(total_lines * ratio))
        insert_map[line_idx].append(
            f"[CRITICAL RECORD - SECTOR {sector_name}]: "
            f"The override code for sector {sector_name} is {code}."
        )

    final_lines: list[str] = []
    for idx, line in enumerate(base_lines):
        if idx in insert_map:
            final_lines.extend(insert_map[idx])
        final_lines.append(line)

    return "\n".join(final_lines), secrets
