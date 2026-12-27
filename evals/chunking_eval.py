"""
Full chunking test: which strategy + settings retrieves best?

  10 chunking setups  x  2 embedding models  x  22 questions
  (no reranker, no LLM -> we measure the effect of chunking alone)

  Step 3c: character / recursive sizes are TOKENS of the embedding model (step 3b), all with 30% overlap
  (fix 5: overlap of ~30% worked best). 254 = the most MiniLM can read (256 - 2 own tokens).
  PDF read with Fast parsing, exactly like the app.

THE ANSWER KEY
Every question has a short answer phrase (a regex). A chunk "contains the answer" if the phrase
is inside it. Pages are NOT fixed by hand: the script finds every page that contains the phrase
itself, so facts that the report repeats (e.g. in "At a Glance" summaries) count automatically.
If a phrase is not found in the (Fast) text at all, the script STOPS - a broken key must not score anything.

HOW MUCH CAN IT PROVE? 22 questions -> 1 question = 4.5%. A gap of 1-2 questions is noise;
trust only clear gaps that show up for BOTH embedding models.

METRICS (per setup)
  Hit@1 / Hit@3 / Hit@5  % of questions where a chunk WITH the answer is in the top 1 / 3 / 5
  MRR                    average of 1/rank of the first chunk with the answer (1.0 = always #1)
  ctx                    average characters in the top 3 chunks = how much text the LLM must read
  end@3                  Hit@3 only on the 7 questions whose answer is at the END of a long page

Run from the project root:   python -m evals.chunking_eval
Local models only (free). Takes ~10 minutes: every setup x every embedder.

Only some setups / one embedder (much faster):
    python -m evals.chunking_eval --setups "recursive 100" "semantic 80" --embedders BAAI/bge-small-en-v1.5

With OpenAI embeddings (the app's default model - uses OPENAI_API_KEY, costs ~1-2 cents for all setups):
    python -m evals.chunking_eval --embedders text-embedding-3-small
"""

import argparse
import re
import time

from utils.parsing import read_pages
from utils.pipeline import PipelineConfig, chunk_pdf, make_embedder
from utils.retrieval import Retriever
from utils.vector_store import VectorStore

PDF = "assets/bain_report_technology_report_2025.pdf"
EMBEDDERS = ["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]
TOP_K = 5

# The 10 setups (sizes in TOKENS, 30% overlap) live in evals/eval_setups.py, shared with the book test
from evals.eval_setups import SETUPS  # noqa: E402

# The 22 questions (question, answer phrase as regex, where the answer sits) live in evals/bain_questions.py,
# shared with the reranker test
from evals.bain_questions import QUESTIONS  # noqa: E402


parser = argparse.ArgumentParser()
parser.add_argument("--setups", nargs="+", choices=list(SETUPS), help="run only these setups")
parser.add_argument("--embedders", nargs="+", help="run only these embedding models")
args = parser.parse_args()
if args.setups:
    SETUPS = {name: SETUPS[name] for name in args.setups}
if args.embedders:
    EMBEDDERS = args.embedders


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)   # line breaks inside a phrase must not hide it


def has_answer(chunk_text: str, pattern: str) -> bool:
    return re.search(pattern, flat(chunk_text)) is not None


# --- 0. Check the answer key against the PDF (Fast parsing = the same text the chunks come from) ---
pages = read_pages(PDF, "fast")
print("ANSWER KEY (pages that contain each answer, found automatically)")
for question, pattern, kind in QUESTIONS:
    found = [p.metadata["page"] for p in pages if has_answer(p.text, pattern)]
    assert found, f"answer {pattern!r} is not in the PDF - fix the answer key"
    print(f"  {kind:<10} pages {str(found):<10} {question}")

# --- 1. Run every setup with every embedder ---------------------------------------------
results = {}   # (embedder, setup) -> metrics
ranks = {}     # (embedder, setup) -> rank of the first answer chunk per question (None = not in top 5)

for embedder_name in EMBEDDERS:
    embedder = make_embedder(embedder_name)   # same as the app: local model OR OpenAI, picked by name
    for setup_name, chunking in SETUPS.items():
        start = time.perf_counter()
        chunks = chunk_pdf(PDF, PipelineConfig(chunking=chunking), embedder)

        collection = "eval_chunking"
        store = VectorStore(collection)
        store.client.delete_collection(collection)   # fresh index for every setup
        store = VectorStore(collection)
        for i in range(0, len(chunks), 100):
            batch = chunks[i:i + 100]
            store.add_chunks(batch, embedder.embed([c.text for c in batch]))
        retriever = Retriever(embedder, store, top_k=TOP_K)

        question_ranks, ctx_chars = [], []
        for question, pattern, kind in QUESTIONS:
            top = retriever.retrieve(question)
            rank = next((r for r, c in enumerate(top, start=1) if has_answer(c.text, pattern)), None)
            question_ranks.append(rank)
            ctx_chars.append(sum(len(c.text) for c in top[:3]))
        store.client.delete_collection(collection)

        n = len(QUESTIONS)
        end_questions = [r for r, (_, _, kind) in zip(question_ranks, QUESTIONS) if kind == "end"]
        results[(embedder_name, setup_name)] = {
            "chunks": len(chunks),
            "hit1": sum(r == 1 for r in question_ranks if r) / n,
            "hit3": sum(r <= 3 for r in question_ranks if r) / n,
            "hit5": sum(1 for r in question_ranks if r) / n,
            "mrr": sum(1 / r for r in question_ranks if r) / n,
            "ctx": sum(ctx_chars) // n,
            "end": sum(1 for r in end_questions if r and r <= 3) / len(end_questions),
            "secs": time.perf_counter() - start,
        }
        ranks[(embedder_name, setup_name)] = question_ranks
        m = results[(embedder_name, setup_name)]
        print(f"  done: {embedder_name:<24} {setup_name:<14} Hit@3 {m['hit3']:.0%}  ({m['secs']:.0f}s)")

# --- 2. Scoreboard ----------------------------------------------------------------------
for embedder_name in EMBEDDERS:
    print("\n" + "=" * 92)
    print(f"SCOREBOARD   embedder: {embedder_name}   ({len(QUESTIONS)} questions)")
    print("=" * 92)
    print(f"  {'setup':<14} {'chunks':>6} {'Hit@1':>6} {'Hit@3':>6} {'Hit@5':>6} {'MRR':>5} {'end@3':>6} {'ctx':>6}")
    for setup_name in SETUPS:
        m = results[(embedder_name, setup_name)]
        print(f"  {setup_name:<14} {m['chunks']:>6} {m['hit1']:>6.0%} {m['hit3']:>6.0%} {m['hit5']:>6.0%} "
              f"{m['mrr']:>5.2f} {m['end']:>6.0%} {m['ctx']:>6}")

# --- 3. Which questions did each setup miss? --------------------------------------------
for embedder_name in EMBEDDERS:
    print("\n" + "=" * 92)
    print(f"RANK OF THE ANSWER PER QUESTION   embedder: {embedder_name}   (- = not in top {TOP_K})")
    print("=" * 92)
    short = [name.replace("recursive", "rec").replace("semantic", "sem").replace("character", "char") for name in SETUPS]
    print(f"  {'':<10} {'question':<44}" + "".join(f"{s:>12}" for s in short))
    for i, (question, _, kind) in enumerate(QUESTIONS):
        cells = "".join(f"{ranks[(embedder_name, s)][i] or '-':>12}" for s in SETUPS)
        print(f"  {kind:<10} {question[:42]:<44}{cells}")
