import random
from collections import defaultdict

from niah_benchmark.defaults import DEFAULT_TOKEN_RATIO, FILLER_WORDS, NEEDLE_POSITIONS


def generate_multi_needle_haystack(
    target_tokens: int,
    token_ratio: float = DEFAULT_TOKEN_RATIO,
) -> tuple[str, dict[str, str]]:
    """Generates synthetic filler text with 4 needles embedded at specific depths."""
    total_words = max(1, int(target_tokens * token_ratio))
    print(
        f"[*] Generating haystack (~{target_tokens:,} target tokens, "
        f"{total_words:,} words @ ratio={token_ratio})..."
    )

    secrets: dict[str, str] = {}
    insert_map: dict[int, list[str]] = defaultdict(list)

    for label, ratio in NEEDLE_POSITIONS.items():
        sector_name = label.split()[0]
        code = f"{sector_name}-{random.randint(100000, 999999)}"
        secrets[label] = code

        word_idx = int(total_words * ratio)
        chunk_idx = (word_idx // 15) * 15
        insert_map[chunk_idx].append(
            f"\n[CRITICAL RECORD - SECTOR {sector_name}]: "
            f"The override code for sector {sector_name} is {code}.\n"
        )

    words = random.choices(FILLER_WORDS, k=total_words)
    chunks: list[str] = []
    for i in range(0, len(words), 15):
        if i in insert_map:
            chunks.extend(insert_map[i])
        sentence = " ".join(words[i : i + 15]).capitalize() + "."
        chunks.append(sentence)

    return " ".join(chunks), secrets
