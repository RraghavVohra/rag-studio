"""
Decomposition module for our modular RAG pipeline (goal 7).

Decomposition = "split a question with several parts into small questions, one search each".

    "How many X, and who made Y?"  --(LLM)-->  "How many X?"  +  "Who made Y?"

Why: one search for two topics often finds only one of them. Measured (python -m evals.two_part_eval):
two-part questions with ALL facts in the 3 chunks went from 5 to 10 of 15 (OpenAI search) and from 3 to 9 (BGE),
the 49 normal questions did not change. Cost: one extra small LLM call per question.
"""

# The prompt does not say what the documents are about: the app must work for any PDF.
SPLIT_PROMPT = """Split the user's question into 2 or 3 small questions. Each one must make sense on its own.
If the question asks only one thing, do not split it: repeat it unchanged.
Write every small question on its own line and start that line with "Q: "."""


def small_questions(reply: str, question: str) -> list[str]:
    """Keep only the "Q: " lines of the LLM's reply (it may also write an opening sentence)."""
    found = [line.strip()[2:].strip() for line in reply.splitlines() if line.strip().startswith("Q:")]
    return found or [question]


def split_question(generator, question: str) -> list[str]:
    """What to search with: the small questions, or just the original if there is nothing to split."""
    try:
        response = generator.client.responses.create(
            model=generator.model_name, instructions=SPLIT_PROMPT, input=question)
        parts = small_questions(response.output_text.strip(), question)
    except Exception as error:   # splitting is only an extra: without it the app still works like before
        print(f"[decomposition] failed, searching with the original question: {error!r}")
        return [question]
    return parts if len(parts) > 1 else [question]


def take_turns(ranked_lists: list[list], n: int, key=lambda item: item) -> list:
    """Best result of every small question first, then every second best, ... without repeats.
    key: what makes two results "the same" (chunks found by two searches carry different scores)."""
    result, seen = [], set()
    for same_place in zip(*ranked_lists):
        for item in same_place:
            if key(item) not in seen:
                seen.add(key(item))
                result.append(item)
    return result[:n]
