"""Query enhancement on the real Bain report: expansion, decomposition and HyDE. Changes nothing in the app.

Run:  python -m evals.query_demo
      python -m evals.query_demo "your own question"

  PLAIN          search with the question itself
  EXPANSION      LLM adds related words      -> search with question + words
  DECOMPOSITION  LLM splits the question     -> one search per small question
  HYDE           LLM guesses an answer       -> search with the guess (then throw the guess away)

Cost: 3 small OpenAI calls per question. The search is the free BGE small model (vectors come from cache/).
No reranker and no final answer here, so you see what each SEARCH finds. This is for learning, not a test:
use NEW questions, not the 49 test questions.
"""
import re
import sys

import numpy as np

from evals.bain_questions import PDF
from evals.hybrid_demo import MODEL, embed_cached
from utils.generation import Generator
from utils.pipeline import PipelineConfig, chunk_pdf, make_embedder

DEFAULT_QUESTION = "How does AI change the work of salespeople, and how does it change the work of programmers?"
SHOW = 3

# The notebook's LLM did not know the documents and took "CrewAI" for airline crews -> tell it the topic.
ABOUT = ("The document is Bain & Company's Technology Report 2025: a business report about AI, software, "
         "data centers, chips, quantum computing, robots and technology investments.")

EXPAND = ABOUT + """
Write 5 to 8 related words or short phrases that help to find the answer to the user's question in this document.
Reply with only the words, separated by commas. Do not use AND, OR or quotes."""

DECOMPOSE = ABOUT + """
Split the user's question into 2 or 3 small questions. Each one must make sense on its own.
If the question asks only one thing, do not split it: repeat it unchanged.
Write every small question on its own line and start that line with "Q: "."""

HYDE = ABOUT + """
Write a short passage (2 to 3 sentences) that could appear in this document and answers the user's question.
Write it like the report, not like a chat. It is only used for searching, so a good guess is fine."""


def ask(client: Generator, instructions: str, question: str) -> str:
    response = client.client.responses.create(model=client.model_name, instructions=instructions, input=question)
    return response.output_text.strip()


def small_questions(reply: str, question: str) -> list[str]:
    """Keep only the "Q: " lines: the notebook also searched for the LLM's opening sentence."""
    found = [line.strip()[2:].strip() for line in reply.splitlines() if line.strip().startswith("Q:")]
    return found or [question]


def take_turns(ranked_lists: list[list[int]], n: int) -> list[int]:
    """Best chunk of every small question first, then every second best, ... without repeats."""
    result = []
    for same_place in zip(*ranked_lists):
        for i in same_place:
            if i not in result:
                result.append(i)
    return result[:n]


def main() -> None:
    questions = sys.argv[1:] or [DEFAULT_QUESTION]
    llm = Generator()
    embedder = make_embedder(MODEL)
    chunks = chunk_pdf(PDF, PipelineConfig(), embedder)   # app defaults: recursive 100/30
    vectors = embed_cached([c.text for c in chunks], embedder)

    def search(vector) -> list[int]:
        return np.argsort(-(vectors @ np.array(vector)))[:10].tolist()

    for question in questions:
        words = ask(llm, EXPAND, question)
        parts = small_questions(ask(llm, DECOMPOSE, question), question)
        guess = ask(llm, HYDE, question)

        plain = search(embedder.embed_query(question))
        results = [
            ("PLAIN", question, plain),
            ("EXPANSION", f"{question} {words}", search(embedder.embed_query(f"{question} {words}"))),
            ("DECOMPOSITION", "\n  ".join(parts), take_turns([search(embedder.embed_query(p)) for p in parts], 10)),
            # the guess looks like a piece of the report, so it is embedded like a chunk, not like a question
            ("HYDE", guess, search(embedder.embed([guess])[0])),
        ]

        print("\n" + "=" * 78 + f"\nQUESTION: {question}\n" + "=" * 78)
        for title, searched_with, ranked in results:
            print(f"\n\n######## {title} ########\nSearched with:\n  {searched_with}\n\nBest {SHOW} chunks:")
            for position, i in enumerate(ranked[:SHOW], start=1):
                note = "" if title == "PLAIN" else ("   [also in PLAIN]" if i in plain[:SHOW] else "   [NEW]")
                print(f"\n{position}. chunk {i}, page {chunks[i].metadata['page']}{note}")
                print("   " + re.sub(r"\s+", " ", chunks[i].text))


if __name__ == "__main__":
    main()
