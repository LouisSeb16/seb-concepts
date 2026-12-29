import random

import tiktoken

enc = tiktoken.get_encoding("cl100k_base")  # rough sizing only; Gemini counts differently

NEEDLE = "The access code for the supply room is 7413."
QUESTION = "What is the access code for the supply room?"


def make_haystack(target_tokens: int, needle_at: float, seed: int = 0) -> str:
    """Filler sentences with the needle inserted at a fraction (0.0 = start, 1.0 = end)."""
    rng = random.Random(seed)  # own random generator, so the same seed gives the same text
    sentences: list[str] = []
    total = 0
    while total < target_tokens:
        s = (f"Note {len(sentences) + 1}: the plant on floor {rng.randint(1, 30)} "
             f"was watered on day {rng.randint(1, 365)}.")
        sentences.append(s)
        total += len(enc.encode(s))
    sentences.insert(int(len(sentences) * needle_at), NEEDLE)
    return "\n".join(sentences)


if __name__ == "__main__":
    for pos in (0.0, 0.5, 1.0):
        text = make_haystack(2000, pos)
        where = text.index(NEEDLE) / len(text)
        print(f"needle_at={pos:.1f}  tokens={len(enc.encode(text))}  needle starts at {where:.0%} of the text")