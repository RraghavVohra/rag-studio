"""Goal 5, step 3: dense + BM25 merged with RRF, on the real Bain report. Changes nothing in the app.

Run:  python -m evals.hybrid_demo
      python -m evals.hybrid_demo "your own question"
Free: local BGE small model. The first run embeds the report, later runs load the vectors from cache/.
Use NEW questions here, not the 49 test questions (those are the exam for step 4).
"""
import hashlib
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from nltk.stem.snowball import SnowballStemmer

from evals.bain_questions import PDF
from utils.pipeline import PipelineConfig, chunk_pdf, make_embedder

MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_QUESTION = "What does ServiceTitan do?"
TOP_K, SHOW, RRF_K = 10, 3, 60


# Common English words that say nothing about the topic: BM25 skips them.
# General grammar words only, NOT picked from our questions or documents.
STOP_WORDS = set("""
a an the this that these those it its he she they them their we us our you your i me my
is are was were be been being am do does did done have has had having can could will would shall should may might must
and or but if then than so as not no nor of at by for from in into on onto to with without about over under between
what which who whom whose when where why how there here
""".split())


STEMMER = SnowballStemmer("english")   # cuts words to their root: employee, employees -> employe


def words(text: str) -> list[str]:
    return [STEMMER.stem(w) for w in re.findall(r"\w+", text.lower()) if w not in STOP_WORDS]


class BM25:
    """Same 3 rules as evals/bm25_demo.py, for any number of chunks."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.counts = [Counter(words(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / len(self.lengths)
        self.found_in = Counter(w for c in self.counts for w in c)
        self.k1, self.b = k1, b

    def score(self, question: str, i: int) -> float:
        total = 0.0
        for w in words(question):
            count = self.counts[i][w]
            if count:
                rarity = math.log(1 + (len(self.counts) - self.found_in[w] + 0.5) / (self.found_in[w] + 0.5))
                penalty = 1 - self.b + self.b * self.lengths[i] / self.average
                total += rarity * count * (self.k1 + 1) / (count + self.k1 * penalty)
        return total

    def search(self, question: str, top_k: int) -> list[int]:
        """Positions of the best chunks, best first. Chunks without any shared word are left out."""
        scores = [self.score(question, i) for i in range(len(self.counts))]
        best = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
        return [i for i in best if scores[i] > 0]


def rrf(*ranked_lists: list[int]) -> list[int]:
    """Merge ranked lists: every list gives a chunk 1 / (60 + position) points."""
    points = Counter()
    for ranked in ranked_lists:
        for position, i in enumerate(ranked, start=1):
            points[i] += 1 / (RRF_K + position)
    return [i for i, _ in points.most_common()]


def embed_cached(texts: list[str], embedder, model: str = MODEL) -> np.ndarray:
    key = hashlib.sha256("\n".join([model, *texts]).encode("utf-8")).hexdigest()[:16]
    path = Path("cache/hybrid_demo") / f"{key}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    vectors = np.load(path).tolist() if path.exists() else []
    while len(vectors) < len(texts):   # saved after every batch: a stopped run continues where it left off
        vectors += embedder.embed(texts[len(vectors):len(vectors) + 64])
        np.save(path, np.array(vectors))
        print(f"embedded {len(vectors)}/{len(texts)} chunks (first run only)", flush=True)
    return np.array(vectors)


def main() -> None:
    questions = sys.argv[1:] or [DEFAULT_QUESTION]
    embedder = make_embedder(MODEL)
    chunks = chunk_pdf(PDF, PipelineConfig(), embedder)   # app defaults: recursive 100/30
    texts = [c.text for c in chunks]
    vectors = embed_cached(texts, embedder)
    bm25 = BM25(texts)

    for question in questions:
        similarity = vectors @ np.array(embedder.embed_query(question))
        dense = np.argsort(-similarity)[:TOP_K].tolist()
        sparse = bm25.search(question, TOP_K)
        merged = rrf(dense, sparse)[:TOP_K]

        def place(ranked, i):
            return f"#{ranked.index(i) + 1}" if i in ranked else "not in top 10"

        print("\n" + "=" * 78 + f"\nQUESTION: {question}\n" + "=" * 78)
        for title, ranked in (("DENSE (meaning)", dense), ("BM25 (exact words)", sparse), ("HYBRID (merged)", merged)):
            print(f"\n--- {title}: best {SHOW} ---")
            for position, i in enumerate(ranked[:SHOW], start=1):
                print(f"\n{position}. chunk {i}, page {chunks[i].metadata['page']}"
                      f"   [dense {place(dense, i)} | BM25 {place(sparse, i)}]")
                print("   " + re.sub(r"\s+", " ", texts[i]))


if __name__ == "__main__":
    main()
