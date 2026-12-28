"""Goal 5, step 4: does hybrid search (dense + BM25, merged with RRF) beat dense search alone?

  dense   top 10 by meaning                                -> ms-marco -> best 3   (the app today)
  hybrid  top 10 by meaning + top 10 by words, merged to 10 -> ms-marco -> best 3

Same 49 questions, chunks and reranker for both; only the search differs.
RULE (saved in notes.txt before this file existed): hybrid goes into the app only if
  (1) BAAI/bge-small-en-v1.5:   hybrid >= dense + 3   AND   (2) text-embedding-3-small: hybrid >= dense - 1

Run from the project root (one search model per run):
    python -m evals.hybrid_eval                                       free BGE search
    python -m evals.hybrid_eval --embedder text-embedding-3-small     OpenAI, ~1 cent
    python -m evals.hybrid_eval --prepare                             only embeds + 1 practice question, no scores
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from evals.bain_questions import PDF as BAIN_PDF, QUESTIONS as BAIN_QUESTIONS
from evals.hybrid_demo import BM25, embed_cached, rrf
from utils.pipeline import PipelineConfig, chunk_pdf, make_embedder
from utils.reranking import CrossEncoderReranker

TOP_K, TOP_N = 10, 3   # the app defaults
BGE, OPENAI = "BAAI/bge-small-en-v1.5", "text-embedding-3-small"
NEEDED = {BGE: 3, OPENAI: -1}     # hybrid minus dense must be at least this
EXPECTED = {BGE: 40, OPENAI: 41}  # dense + ms-marco in goal 4: checks that this test is built correctly
BOOK_FILES = ["evals/data/atomic_habits_questions.json", "evals/data/atomic_habits_questions_partB.json"]


def has(chunk, fact: str) -> bool:
    return re.search(fact, re.sub(r"\s+", " ", chunk.text)) is not None


def all_facts(chunks, facts) -> bool:
    return all(any(has(c, f) for c in chunks) for f in facts)


def load_documents() -> dict:
    book = [json.loads(Path(p).read_text(encoding="utf-8")) for p in BOOK_FILES]
    return {
        "Bain": (BAIN_PDF, [{"id": f"R{i}", "question": q, "facts": [f]}
                            for i, (q, f, _) in enumerate(BAIN_QUESTIONS, start=1)]),
        "Book": (book[0]["pdf"], [q for part in book for q in part["questions"]]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder", choices=list(NEEDED), default=BGE)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()

    embedder = make_embedder(args.embedder)
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2", top_n=TOP_N)
    rows = []   # (document, id, {search: (facts in the top 10, facts in the best 3)})
    for name, (pdf, questions) in load_documents().items():
        chunks = chunk_pdf(pdf, PipelineConfig(), embedder)
        print(f"{name}: {len(chunks)} chunks", flush=True)
        texts = [c.text for c in chunks]
        vectors = embed_cached(texts, embedder, args.embedder)
        bm25 = BM25(texts)
        if args.prepare:
            questions = [{"id": "practice", "question": "What is this document about?", "facts": ["."]}]
        for q in questions:
            similarity = vectors @ np.array(embedder.embed_query(q["question"]))
            dense = np.argsort(-similarity)[:TOP_K].tolist()
            hybrid = rrf(dense, bm25.search(q["question"], TOP_K))[:TOP_K]
            result = {}
            for search, ranked in (("dense", dense), ("hybrid", hybrid)):
                candidates = [chunks[i] for i in ranked]
                best = reranker.rerank(q["question"], candidates)
                result[search] = (all_facts(candidates, q["facts"]), all_facts(best, q["facts"]))
            rows.append((name, q["id"], result))
        print(f"  {len(questions)} questions done", flush=True)
    if args.prepare:
        print("PREPARED: vectors saved, both searches and the reranker work. No exam question was used.")
        return

    print(f"\nSEARCH MODEL: {args.embedder}   (questions with ALL facts found)")
    print(f"  {'':<8}{'in the best 3':>32}{'in the top 10':>18}")
    print(f"  {'search':<8}{'Bain':>10}{'Book':>10}{'TOTAL':>12}{'TOTAL':>18}")
    total = {}
    for search in ("dense", "hybrid"):
        per_doc = [sum(r[search][1] for d, _, r in rows if d == doc) for doc in ("Bain", "Book")]
        total[search] = sum(per_doc)
        top10 = sum(r[search][0] for _, _, r in rows)
        print(f"  {search:<8}{per_doc[0]:>10}{per_doc[1]:>10}{total[search]:>12}{top10:>18}")

    fixed = [i for _, i, r in rows if r["hybrid"][1] and not r["dense"][1]]
    broken = [i for _, i, r in rows if r["dense"][1] and not r["hybrid"][1]]
    print(f"\n  hybrid fixed : {', '.join(fixed) or '-'}\n  hybrid broke : {', '.join(broken) or '-'}")

    difference, needed = total["hybrid"] - total["dense"], NEEDED[args.embedder]
    print(f"\n  CHECK dense = {total['dense']} (goal 4 gave {EXPECTED[args.embedder]})")
    print(f"  RULE  hybrid - dense = {difference:+d}, needed at least {needed:+d}"
          f" -> {'PASS' if difference >= needed else 'FAIL'} for this search model")


if __name__ == "__main__":
    main()
