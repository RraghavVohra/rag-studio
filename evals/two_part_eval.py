"""Goal 7: do two simple changes help with two-part questions?

  today   question                 -> top 10 -> ms-marco -> best 3   (the app today)
  A       same, but contents pages are left out of the search
  B       small questions, each    -> top 10 -> ms-marco -> best 3, then they take turns to fill 3 places
  A+B     both

RULE (saved in notes.txt before this file existed), decided on OpenAI search only:
  A: keep if it passes at least as many as today, on the 15 new AND the 49 old questions
  B: keep if it passes at least 3 more of the 15 new AND no fewer of the 49 old, compared with the app without B
     (= with A if A was kept, else today)
PASS = all facts of the question are in the 3 chunks sent to the LLM.

First:  python -m evals.split_questions                                  (once, saves the small questions)
Run:    python -m evals.two_part_eval --embedder text-embedding-3-small  (OpenAI, ~1 cent; this one decides)
        python -m evals.two_part_eval                                    (free BGE search, only reported)
        python -m evals.two_part_eval --prepare                          (1 practice question, no exam scores)
"""
import argparse

import numpy as np

from evals.hybrid_demo import embed_cached
from evals.hybrid_eval import BGE, EXPECTED, OPENAI, TOP_K, TOP_N, all_facts, load_documents
from evals.split_questions import load_small_questions
from evals.two_part_questions import QUESTIONS as NEW_QUESTIONS
from utils.decomposition import take_turns
from utils.parsing import is_contents_page, read_pages
from utils.pipeline import PipelineConfig, chunk_pdf, make_embedder
from utils.reranking import CrossEncoderReranker

VERSIONS = ("today", "A", "B", "A+B")
B_NEEDS = 3   # B must pass this many more of the 15 new questions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder", choices=[BGE, OPENAI], default=BGE)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()

    embedder = make_embedder(args.embedder)
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2", top_n=TOP_N)
    small = load_small_questions()
    documents = load_documents()
    documents["Bain"][1].extend({"id": f"T{i}", "question": q, "facts": [fact for fact, _ in facts]}
                                for i, (q, *facts) in enumerate(NEW_QUESTIONS, start=1))
    if args.prepare:
        practice = {"id": "practice", "question": "Who wrote this, and what is it about?", "facts": ["."]}
        documents = {name: (pdf, [practice]) for name, (pdf, _) in documents.items()}
        small = {"practice": ["Who wrote this?", "What is it about?"]}

    rows = []   # (id, {version: passed?})
    for name, (pdf, questions) in documents.items():
        chunks = chunk_pdf(pdf, PipelineConfig(), embedder)
        number = {(c.metadata["page"], c.text): i for i, c in enumerate(chunks)}
        vectors = embed_cached([c.text for c in chunks], embedder, args.embedder)
        contents = sorted(p.metadata["page"] for p in read_pages(pdf, "fast") if is_contents_page(p.text))
        left_out = [i for i, c in enumerate(chunks) if c.metadata["page"] in contents]
        print(f"{name}: {len(chunks)} chunks; A leaves out pages {contents} = {len(left_out)} chunks", flush=True)

        # every text we search with, embedded once (OpenAI: all in one call)
        texts = list(dict.fromkeys(t for q in questions for t in [q["question"], *small[q["id"]]]))
        embedded = embedder.embed(texts) if args.embedder == OPENAI else [embedder.embed_query(t) for t in texts]
        query_vectors = dict(zip(texts, embedded))
        seen = {}

        def best_chunks(text: str, without_contents: bool) -> list[int]:
            similarity = vectors @ np.array(query_vectors[text])
            if without_contents:
                similarity[left_out] = -np.inf
            top = np.argsort(-similarity)[:TOP_K].tolist()
            if (text, *top) not in seen:   # same question + same candidates = same answer, no need to rerank again
                best = reranker.rerank(text, [chunks[i] for i in top])
                seen[(text, *top)] = [number[(c.metadata["page"], c.text)] for c in best]
            return seen[(text, *top)]

        for q in questions:
            result = {}
            for version in VERSIONS:
                searches = small[q["id"]] if "B" in version else [q["question"]]
                found = take_turns([best_chunks(t, "A" in version) for t in searches], TOP_N)
                assert len(found) == TOP_N, f"{q['id']} {version}: {len(found)} chunks"
                result[version] = all_facts([chunks[i] for i in found], q["facts"])
            rows.append((q["id"], result))
        print(f"  {len(questions)} questions done", flush=True)
    if args.prepare:
        print("PREPARED: all 4 versions work and send 3 chunks. No exam question was used.")
        return

    new = [(i, r) for i, r in rows if i.startswith("T")]
    old = [(i, r) for i, r in rows if not i.startswith("T")]
    score = {v: (sum(r[v] for _, r in new), sum(r[v] for _, r in old)) for v in VERSIONS}
    print(f"\nSEARCH MODEL: {args.embedder}   (questions with ALL facts in the 3 chunks)")
    print(f"  {'version':<10}{f'new ({len(new)})':>10}{f'old ({len(old)})':>10}")
    for v in VERSIONS:
        print(f"  {v:<10}{score[v][0]:>10}{score[v][1]:>10}")
    for v in VERSIONS[1:]:
        fixed = [i for i, r in rows if r[v] and not r["today"]]
        broken = [i for i, r in rows if r["today"] and not r[v]]
        print(f"\n  {v} fixed: {', '.join(fixed) or '-'}\n  {v} broke: {', '.join(broken) or '-'}")

    print(f"\n  CHECK today on the old 49 = {score['today'][1]} (goal 4 gave {EXPECTED[args.embedder]})")
    keep_a = score["A"][0] >= score["today"][0] and score["A"][1] >= score["today"][1]
    without_b, with_b = ("A", "A+B") if keep_a else ("today", "B")
    more_new = score[with_b][0] - score[without_b][0]
    more_old = score[with_b][1] - score[without_b][1]
    keep_b = more_new >= B_NEEDS and more_old >= 0
    if args.embedder != OPENAI:
        print("  Only reported: the rule is decided on OpenAI search. If it decided:")
    print(f"  RULE A: new {score['A'][0] - score['today'][0]:+d}, old {score['A'][1] - score['today'][1]:+d}"
          f" (both needed >= 0) -> {'KEEP' if keep_a else 'DO NOT KEEP'}")
    print(f"  RULE B ({with_b} against {without_b}): new {more_new:+d} (needed +{B_NEEDS}), old {more_old:+d}"
          f" (needed >= 0) -> {'KEEP' if keep_b else 'DO NOT KEEP'}")


if __name__ == "__main__":
    main()
