"""
Atomic Habits test (the 2nd document): does the semantic-80 default also hold on a BOOK?

QUESTIONS (frozen BEFORE any test; local only - gitignored, they quote the book)
  Part A: 10 questions written by the USER (all Chapter 19; 4 are multi-part)
  Part B: 17 questions from RANDOM pages (seed 42, LLM-written, human-reviewed, 3 removed by fixed rules)
Every answer part ("fact") = exact words from the book, checked automatically.

SCORES per setup  (top 3 = what the LLM reads)
  Full@3    % of questions where ALL facts are in the top 3 chunks (= the complete answer was found)
  Recall@3  average share of facts found in the top 3 (multi-part questions get partial credit)
  Full@5    like Full@3, top 5
  MRR       1 / rank of the first chunk that contains any fact (1.0 = always first)
  A / B     Full@3 on Part A (user, one chapter) and Part B (random pages, whole book) separately
  ctx       characters in the top 3 = how much text the LLM must read
27 questions -> 1 question = 3.7%. Trust only clear gaps that show up for EVERY model.

Run from the project root:
    python -m evals.book_eval                                        MiniLM + BGE (local, free, long: the book is ~4x Bain)
    python -m evals.book_eval --embedders text-embedding-3-small     OpenAI (the app default, a few cents)
    python -m evals.book_eval --setups "page-wise" "recursive 100" "semantic 80"   only some setups
"""

import argparse
import json
import re
import time
from pathlib import Path

from evals.eval_setups import SETUPS
from utils.parsing import read_pages
from utils.pipeline import PipelineConfig, chunk_pdf, make_embedder
from utils.retrieval import Retriever
from utils.vector_store import VectorStore

QUESTION_FILES = ["evals/data/atomic_habits_questions.json", "evals/data/atomic_habits_questions_partB.json"]
EMBEDDERS = ["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]
TOP_K = 5

parser = argparse.ArgumentParser()
parser.add_argument("--setups", nargs="+", choices=list(SETUPS), help="run only these setups")
parser.add_argument("--embedders", nargs="+", help="run only these embedding models")
args = parser.parse_args()
if args.setups:
    SETUPS = {name: SETUPS[name] for name in args.setups}
if args.embedders:
    EMBEDDERS = args.embedders

questions = []
for path in QUESTION_FILES:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    PDF = data["pdf"]
    questions += data["questions"]


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)   # line breaks inside a phrase must not hide it


def has(text: str, pattern: str) -> bool:
    return re.search(pattern, flat(text)) is not None


# --- 0. Check the answer key against the book (Fast parsing = the same text the chunks come from) ---
pages = read_pages(PDF, "fast")
print(f"ANSWER KEY ({len(questions)} questions; pages that contain each fact, found automatically)")
for q in questions:
    fact_pages = []
    for fact in q["facts"]:
        found = [p.metadata["page"] for p in pages if has(p.text, fact)]
        assert found, f"{q['id']}: phrase {fact!r} is not in the book - fix the key before scoring (typo only)"
        fact_pages.append(found)
    print(f"  {q['id']:<4} facts on pages {str(fact_pages):<28} {q['question'][:70]}")

# --- 1. Run every setup with every embedder ----------------------------------------------------
results, cells = {}, {}   # (embedder, setup) -> metrics / per-question cell text

for embedder_name in EMBEDDERS:
    embedder = make_embedder(embedder_name)   # same as the app: local model OR OpenAI, picked by name
    for setup_name, chunking in SETUPS.items():
        start = time.perf_counter()
        chunks = chunk_pdf(PDF, PipelineConfig(chunking=chunking), embedder)

        collection = "eval_book"
        store = VectorStore(collection)
        store.client.delete_collection(collection)   # fresh index for every setup
        store = VectorStore(collection)
        for i in range(0, len(chunks), 100):
            batch = chunks[i:i + 100]
            store.add_chunks(batch, embedder.embed([c.text for c in batch]))
        retriever = Retriever(embedder, store, top_k=TOP_K)

        rows, row_cells, ctx = [], [], []
        for q in questions:
            top = retriever.retrieve(q["question"])
            found3 = [any(has(c.text, f) for c in top[:3]) for f in q["facts"]]
            found5 = [any(has(c.text, f) for c in top) for f in q["facts"]]
            first = next((r for r, c in enumerate(top, start=1) if any(has(c.text, f) for f in q["facts"])), None)
            rows.append({"part": q["id"][0], "recall3": sum(found3) / len(found3),
                         "full3": all(found3), "full5": all(found5), "first": first})
            # single fact -> rank of the chunk (- = not in top 5); multi-part -> facts found in top 3, e.g. "2/3"
            row_cells.append(str(first or "-") if len(q["facts"]) == 1 else f"{sum(found3)}/{len(found3)}")
            ctx.append(sum(len(c.text) for c in top[:3]))
        store.client.delete_collection(collection)

        def share(part=None, key="full3"):
            selected = [r for r in rows if part is None or r["part"] == part]
            return sum(r[key] for r in selected) / len(selected)

        results[(embedder_name, setup_name)] = {
            "chunks": len(chunks),
            "full3": share(), "recall3": share(key="recall3"), "full5": share(key="full5"),
            "mrr": sum(1 / r["first"] for r in rows if r["first"]) / len(rows),
            "A": share("A"), "B": share("B"),
            "ctx": sum(ctx) // len(ctx),
            "secs": time.perf_counter() - start,
        }
        cells[(embedder_name, setup_name)] = row_cells
        m = results[(embedder_name, setup_name)]
        print(f"  done: {embedder_name:<24} {setup_name:<14} Full@3 {m['full3']:.0%}  ({m['secs']:.0f}s)")

# --- 2. Scoreboard --------------------------------------------------------------------------------
for embedder_name in EMBEDDERS:
    print("\n" + "=" * 100)
    print(f"SCOREBOARD   embedder: {embedder_name}   ({len(questions)} questions: "
          f"A = user's 10, B = 17 random pages)")
    print("=" * 100)
    print(f"  {'setup':<14} {'chunks':>6} {'Full@3':>7} {'Recall@3':>9} {'Full@5':>7} {'MRR':>5} "
          f"{'A':>5} {'B':>5} {'ctx':>6}")
    for setup_name in SETUPS:
        m = results[(embedder_name, setup_name)]
        print(f"  {setup_name:<14} {m['chunks']:>6} {m['full3']:>7.0%} {m['recall3']:>9.0%} {m['full5']:>7.0%} "
              f"{m['mrr']:>5.2f} {m['A']:>5.0%} {m['B']:>5.0%} {m['ctx']:>6}")

# --- 3. Per question ------------------------------------------------------------------------------
for embedder_name in EMBEDDERS:
    print("\n" + "=" * 100)
    print(f"PER QUESTION   embedder: {embedder_name}   (rank of the answer chunk, - = not in top {TOP_K}; "
          f"multi-part: facts found in top 3)")
    print("=" * 100)
    short = [name.replace("recursive", "rec").replace("semantic", "sem").replace("character", "char") for name in SETUPS]
    print(f"  {'':<5}{'question':<44}" + "".join(f"{s:>10}" for s in short))
    for i, q in enumerate(questions):
        row = "".join(f"{cells[(embedder_name, s)][i]:>10}" for s in SETUPS)
        print(f"  {q['id']:<5}{q['question'][:42]:<44}{row}")
