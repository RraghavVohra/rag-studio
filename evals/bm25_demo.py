"""Goal 5, step 2: BM25 (keyword search) by hand on 3 tiny chunks.

Run:  python -m evals.bm25_demo
No AI model, no API, no install - only counting words.
"""
import math
import re

CHUNKS = {
    "A": "Mistral has fewer than 500 employees",
    "B": "The company has new employees",
    "C": "The startup is growing and the company is hiring",
}
QUESTIONS = ["How many employees does Mistral have?", "How large is the staff?"]

K1 = 1.5   # rule 2: how quickly repeating a word stops helping
B = 0.75   # rule 3: how strong the penalty for long chunks is


def words(text: str) -> list[str]:
    """Lowercase words and numbers, without punctuation."""
    return re.findall(r"\w+", text.lower())


CHUNK_WORDS = {name: words(text) for name, text in CHUNKS.items()}
AVERAGE_LENGTH = sum(len(w) for w in CHUNK_WORDS.values()) / len(CHUNK_WORDS)


def rarity(word: str) -> float:
    """Rule 1: a word found in few chunks gets a high weight."""
    found_in = sum(word in w for w in CHUNK_WORDS.values())
    return math.log(1 + (len(CHUNK_WORDS) - found_in + 0.5) / (found_in + 0.5))


def word_score(word: str, chunk: list[str]) -> float:
    """Points one question word gives to one chunk (0 if the chunk doesn't have it)."""
    count = chunk.count(word)
    length_penalty = 1 - B + B * len(chunk) / AVERAGE_LENGTH          # rule 3
    repeats = count * (K1 + 1) / (count + K1 * length_penalty)        # rule 2
    return rarity(word) * repeats                                     # rule 1


def main() -> None:
    for question in QUESTIONS:
        print(f"\nQUESTION: {question}")
        results = []
        for name, chunk in CHUNK_WORDS.items():
            points = {w: word_score(w, chunk) for w in words(question) if w in chunk}
            results.append((sum(points.values()), name, points))
        for score, name, points in sorted(results, key=lambda r: -r[0]):
            why = ", ".join(f"{w} {p:.2f}" for w, p in points.items()) or "no shared words"
            print(f"  {score:.2f}  {name}: {CHUNKS[name]}\n        ({why})")


if __name__ == "__main__":
    main()
