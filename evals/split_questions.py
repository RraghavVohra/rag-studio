"""Goal 7, version B: split the 15 new + 49 old questions into small questions, once, and save them.

Every test run then uses the SAME small questions (the LLM's words can change between calls).
No search here. Cost: one small OpenAI call per question that is not saved yet.
Saved in cache/ (not on GitHub: some questions quote the copyrighted book).

Run:  python -m evals.split_questions
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evals.hybrid_eval import load_documents
from evals.query_demo import ask, small_questions
from evals.two_part_questions import QUESTIONS as NEW_QUESTIONS
from utils.generation import Generator

SAVED = Path("cache/two_part/small_questions.json")

# Unlike query_demo, the prompt does not say what the document is about: the app must work for any PDF.
SPLIT = """Split the user's question into 2 or 3 small questions. Each one must make sense on its own.
If the question asks only one thing, do not split it: repeat it unchanged.
Write every small question on its own line and start that line with "Q: "."""


def all_questions() -> dict[str, str]:
    """id -> question: T1-T15 (new) and the 49 old ones."""
    questions = {f"T{i}": q for i, (q, *_) in enumerate(NEW_QUESTIONS, start=1)}
    for _, old in load_documents().values():
        questions.update({q["id"]: q["question"] for q in old})
    return questions


def load_small_questions() -> dict[str, list[str]]:
    """id -> what to search with. One small question = nothing to split -> the original question."""
    saved = json.loads(SAVED.read_text(encoding="utf-8"))
    result = {}
    for id_, question in all_questions().items():
        if saved[id_]["question"] != question:
            raise ValueError(f"{id_} changed after it was split - run python -m evals.split_questions")
        parts = saved[id_]["parts"]
        result[id_] = parts if len(parts) > 1 else [question]
    return result


def main() -> None:
    questions = all_questions()
    saved = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {}
    todo = [i for i, q in questions.items() if saved.get(i, {}).get("question") != q]
    llm = Generator()
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(lambda i: ask(llm, SPLIT, questions[i]), todo))
    for id_, reply in zip(todo, replies):
        saved[id_] = {"question": questions[id_], "parts": small_questions(reply, questions[id_]), "reply": reply}
    SAVED.parent.mkdir(parents=True, exist_ok=True)
    SAVED.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")

    small = load_small_questions()
    print(f"{len(questions)} questions, {len(todo)} sent to {llm.model_name}\n")
    for id_ in questions:
        if id_.startswith("T"):
            print(f"{id_}. {questions[id_]}")
            print("".join(f"     - {part}\n" for part in small[id_]))
    old = [i for i in questions if not i.startswith("T")]
    print(f"OLD questions: {len(old)}, split: {', '.join(i for i in old if len(small[i]) > 1) or 'none'}")


if __name__ == "__main__":
    main()
