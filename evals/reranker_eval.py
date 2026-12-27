"""
Goal 4: rerankers - Cohere (paid API) vs 3 open-source cross-encoders (free, local).

THE TEST (the app's real settings): Fast parsing, recursive 100/30 tokens, OpenAI text-embedding-3-small,
retrieve the top 10, reranker keeps the best 3 (what the LLM reads).
Same 49 questions as the chunking tests: 22 Bain (evals/bain_questions.py) + 27 Atomic Habits
(10 written by the user + 17 random-page, frozen, local only).

FAIR: the search runs ONCE per question; every option re-orders exactly the same 10 candidates.
  none        = plain vector order (the baseline - a reranker that doesn't beat it isn't worth it)
  cohere      = rerank-v3.5 (app default today, paid per search)
  ms-marco    = cross-encoder/ms-marco-MiniLM-L-6-v2  (22M params, fast)
  bge-base    = BAAI/bge-reranker-base                 (278M params)
  bge-m3      = BAAI/bge-reranker-v2-m3                (568M params, slow on CPU)

SCORES
  Full@3    questions where ALL answer facts are in the best 3 (complete answer reaches the LLM)
  Recall@3  share of answer facts in the best 3 (partial credit for multi-part questions)
  MRR       1 / rank of the first chunk (of the best 3) that contains a fact
  ms/q      reranking time per question on this machine (Cohere: network round trip)
  CEILING   questions whose facts are all somewhere in the top 10 = the best ANY reranker can reach

RULE (fixed BEFORE running): a free reranker becomes the app default only if
  (1) its Full@3 total over the 49 questions is at most 2 questions behind Cohere, AND
  (2) it takes <= 1 second per question on this laptop.
  If NO reranker beats "none" by 3+ questions, reranking doesn't help on these documents.

Cost: ~1 cent of OpenAI embeddings + 49 Cohere rerank calls (trial key: ~10/min -> the script waits and retries).
Run from the project root:
    python -m evals.reranker_eval
    python -m evals.reranker_eval --rerankers none ms-marco bge-base     (only some)
    python -m evals.reranker_eval --embedder BAAI/bge-small-en-v1.5      (free local search: more room for a reranker)
Load only the rerankers you need: several big models at once can run out of memory and distort the speed (ms/q).
"""

import argparse
import json
import re
import time
from pathlib import Path

from evals.bain_questions import PDF as BAIN_PDF, QUESTIONS as BAIN_QUESTIONS
from utils.pipeline import PipelineConfig, chunk_pdf, make_embedder
from utils.reranking import CohereReranker, CrossEncoderReranker
from utils.retrieval import Retriever
from utils.vector_store import VectorStore

EMBEDDER = "text-embedding-3-small"   # the app default
TOP_K, TOP_N = 10, 3                  # the app defaults: retrieve 10, keep the best 3
RERANKERS = {
    "none": None,
    "cohere": lambda: CohereReranker("rerank-v3.5", top_n=TOP_N),
    "ms-marco": lambda: CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2", top_n=TOP_N),
    "bge-base": lambda: CrossEncoderReranker("BAAI/bge-reranker-base", top_n=TOP_N),
    "bge-m3": lambda: CrossEncoderReranker("BAAI/bge-reranker-v2-m3", top_n=TOP_N),
}
BOOK_FILES = ["evals/data/atomic_habits_questions.json", "evals/data/atomic_habits_questions_partB.json"]

parser = argparse.ArgumentParser()
parser.add_argument("--rerankers", nargs="+", choices=list(RERANKERS), default=list(RERANKERS))
parser.add_argument("--embedder", default=EMBEDDER, help="search model (default: OpenAI, the app default)")
args = parser.parse_args()
EMBEDDER = args.embedder


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def has(text: str, pattern: str) -> bool:
    return re.search(pattern, flat(text)) is not None


def rerank_with_retry(reranker, question, candidates):
    """Cohere's trial key allows ~10 calls/minute: on 'too many requests' wait and try again.
    Returns (best chunks, seconds) - the waiting time is NOT counted as reranking time."""
    for attempt in range(8):
        try:
            start = time.perf_counter()
            best = reranker.rerank(question, candidates)
            return best, time.perf_counter() - start
        except Exception as error:   # noqa: BLE001 - only rate limits are retried, everything else is re-raised
            if "429" in str(error) or "TooManyRequests" in type(error).__name__:
                print(f"    (rate limit - waiting 10 s, attempt {attempt + 1})")
                time.sleep(10)
                continue
            raise
    raise RuntimeError("still rate-limited after 8 attempts")


# --- 0. The two documents and their questions (same format: id, question, list of fact regexes) -----------
documents = {
    "Bain": (BAIN_PDF, [{"id": f"R{i + 1}", "question": q, "facts": [p]} for i, (q, p, _) in enumerate(BAIN_QUESTIONS)]),
}
book_questions = []
for path in BOOK_FILES:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    book_pdf = data["pdf"]
    book_questions += data["questions"]
documents["Book"] = (book_pdf, book_questions)

rerankers = {name: (RERANKERS[name]() if RERANKERS[name] else None) for name in args.rerankers}
embedder = make_embedder(EMBEDDER)

# --- 1. Per document: index once, search once per question, every reranker re-orders the same 10 ------------
results = {}   # (document, reranker) -> list of per-question rows
ceiling = {}
for doc_name, (pdf, questions) in documents.items():
    chunks = chunk_pdf(pdf, PipelineConfig(), embedder)   # PipelineConfig() = app defaults (recursive 100/30)
    collection = "eval_rerank"
    store = VectorStore(collection)
    store.client.delete_collection(collection)
    store = VectorStore(collection)
    for i in range(0, len(chunks), 100):
        batch = chunks[i:i + 100]
        store.add_chunks(batch, embedder.embed([c.text for c in batch]))
    retriever = Retriever(embedder, store, top_k=TOP_K)
    print(f"\n{doc_name}: {len(chunks)} chunks, {len(questions)} questions")

    ceiling[doc_name] = 0
    for q in questions:
        candidates = retriever.retrieve(q["question"])
        ceiling[doc_name] += all(any(has(c.text, f) for c in candidates) for f in q["facts"])
        for name, reranker in rerankers.items():
            if reranker is None:
                best, seconds = candidates[:TOP_N], 0.0
            else:
                best, seconds = rerank_with_retry(reranker, q["question"], candidates)
            found = [any(has(c.text, f) for c in best) for f in q["facts"]]
            first = next((r for r, c in enumerate(best, start=1) if any(has(c.text, f) for f in q["facts"])), None)
            results.setdefault((doc_name, name), []).append(
                {"id": q["id"], "full": all(found), "recall": sum(found) / len(found),
                 "rr": 1 / first if first else 0.0, "seconds": seconds, "first": first})
    store.client.delete_collection(collection)
    print("  done")


# --- 2. Scoreboard: per document + total ------------------------------------------------------------------
def line(label, rows, n_questions):
    full = sum(r["full"] for r in rows)
    recall = sum(r["recall"] for r in rows) / len(rows)
    mrr = sum(r["rr"] for r in rows) / len(rows)
    ms = 1000 * sum(r["seconds"] for r in rows) / len(rows)
    return f"  {label:<10} {full:>3} of {n_questions:<4} {recall:>8.0%} {mrr:>6.2f} {ms:>8.0f}"


for doc_name, (_, questions) in documents.items():
    print("\n" + "=" * 70)
    print(f"{doc_name}   ({len(questions)} questions, ceiling = {ceiling[doc_name]} have every fact in the top 10)")
    print("=" * 70)
    print(f"  {'reranker':<10} {'Full@3':>11} {'Recall@3':>8} {'MRR':>6} {'ms/q':>8}")
    for name in rerankers:
        print(line(name, results[(doc_name, name)], len(questions)))

total_questions = sum(len(q) for _, q in documents.values())
print("\n" + "=" * 70)
print(f"TOTAL   ({total_questions} questions, ceiling = {sum(ceiling.values())})")
print("=" * 70)
print(f"  {'reranker':<10} {'Full@3':>11} {'Recall@3':>8} {'MRR':>6} {'ms/q':>8}")
for name in rerankers:
    rows = [r for doc_name in documents for r in results[(doc_name, name)]]
    print(line(name, rows, total_questions))

# --- 3. Per question: rank of the first answer chunk in the best 3 (- = not in the best 3) --------------------
print("\n" + "=" * 70)
print("PER QUESTION   (rank in the best 3; multi-part: Full@3 yes/no shown as + / -)")
print("=" * 70)
print(f"  {'id':<5}" + "".join(f"{name:>10}" for name in rerankers))
for doc_name, (_, questions) in documents.items():
    for i, q in enumerate(questions):
        cells = []
        for name in rerankers:
            row = results[(doc_name, name)][i]
            cells.append(("+" if row["full"] else "-") if len(q["facts"]) > 1 else str(row["first"] or "-"))
        print(f"  {q['id']:<5}" + "".join(f"{c:>10}" for c in cells))
