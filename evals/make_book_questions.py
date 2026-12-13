"""
Part B of the Atomic Habits test: 20 questions from RANDOM pages (nobody chooses the pages).

  1. candidate pages by RULE: main chapters only (from Chapter 1; no endnotes, no index), not Chapter 19
     (the user's Part A questions already cover it), at least 1000 characters of text
  2. random pick of 20 pages with a FIXED seed (42) -> anyone who reruns this gets the same 20 pages
  3. an LLM (the app's own, gpt-5.6-luna) writes ONE question per page: in its own words (not copying the page),
     plus an EXACT quote from the page that contains the answer (so the test can check it automatically)
  4. the quote must really exist on that page -> otherwise ask once more, then drop the page
  5. output = a DRAFT for human review: evals/data/atomic_habits_questions_partB.json (gitignored, quotes the book)
     -> we review it together and freeze it BEFORE running any test

Cost: ~1 cent (20-40 short LLM calls). Sends the text of ~20 book pages to OpenAI (testing only).
Run from the project root:
    python -m evals.make_book_questions
"""

import json
import os
import random
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from utils.parsing import fast_page_texts

PDF = "assets/Atomic Habits - James Clear.pdf"
OUT = Path("evals/data/atomic_habits_questions_partB.json")
MODEL = "gpt-5.6-luna"
SEED = 42
N_QUESTIONS = 20
MIN_CHARS = 1000
CHAPTER_19 = range(182, 189)   # PDF pages 182-188 (found by the keyword search) = Part A's chapter

PROMPT = """You are helping build a test for a search system that answers questions about a book.
Below is ONE page of the book. Write ONE question that a curious reader of the book might ask,
which THIS page answers.

Rules:
- Ask in your own words. Do NOT copy phrases from the page: rephrase, use different words.
- The question must make sense on its own (never write "this page", "this chapter", "the author here").
- The answer must be a specific fact or idea from this page, not a general theme of the whole book.
- answer_quote: copy EXACTLY 3 to 12 consecutive words from the page that contain the answer.
  Copy them character by character, including punctuation.

Return ONLY JSON, nothing else: {{"question": "...", "answer_quote": "..."}}

PAGE:
{page}"""


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def looks_like_back_matter(text: str) -> bool:
    """General rule, not hand-picked pages: endnotes are full of citations, the index full of page-number lists."""
    citations = len(re.findall(r"\(\d{4}\)|doi:|\(New York:|\(London:", text))
    index_refs = len(re.findall(r", \d{1,3}(?:[–-]\d{1,3})?(?:,|\s)", text))
    return citations >= 3 or index_refs >= 15


def ask_llm(client: OpenAI, page_text: str, feedback: str = "") -> dict | None:
    response = client.responses.create(model=MODEL, input=PROMPT.format(page=page_text) + feedback)
    match = re.search(r"\{.*\}", response.output_text, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if {"question", "answer_quote"} <= data.keys() else None


load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
pages = fast_page_texts(PDF)
page_flat = {p.metadata["page"]: flat(p.text) for p in pages}

# --- 1. candidate pages by rule -------------------------------------------------------------
chapter_1 = next(p.metadata["page"] for p in pages
                 if p.metadata["page"] > 10 and "The Surprising Power of Atomic Habits" in p.text)
skipped = {"front matter (before Chapter 1)": 0, "endnotes / index": 0, "Chapter 19 (Part A)": 0,
           f"short (< {MIN_CHARS} chars)": 0}
candidates = []
for page in pages:
    number, text = page.metadata["page"], page_flat[page.metadata["page"]]
    if number < chapter_1:
        skipped["front matter (before Chapter 1)"] += 1
    elif looks_like_back_matter(text):
        skipped["endnotes / index"] += 1
    elif number in CHAPTER_19:
        skipped["Chapter 19 (Part A)"] += 1
    elif len(text) < MIN_CHARS:
        skipped[f"short (< {MIN_CHARS} chars)"] += 1
    else:
        candidates.append(number)

print(f"Chapter 1 starts on PDF page {chapter_1}.  {len(candidates)} candidate pages.  Skipped:")
for reason, count in skipped.items():
    print(f"   {count:>4}  {reason}")

# --- 2. random pick with a fixed seed ---------------------------------------------------------
picked = sorted(random.Random(SEED).sample(candidates, N_QUESTIONS))
print(f"\nRandom pick (seed {SEED}): pages {picked}\n")

# --- 3 + 4. one question per page, quote must exist on the page ----------------------------------
questions, dropped = [], []
for number in picked:
    text = page_flat[number]
    result = ask_llm(client, text)
    if result and flat(result["answer_quote"]) not in text:   # quote not copied exactly -> one more try
        result = ask_llm(client, text, "\n\nYour previous answer_quote was NOT an exact copy from the page. "
                                       "Copy the words exactly.")
    if not result or flat(result["answer_quote"]) not in text:
        dropped.append(number)
        print(f"  p.{number:<4} DROPPED (no exact quote)")
        continue

    quote = flat(result["answer_quote"])
    found_on = [n for n, t in page_flat.items() if quote in t]
    questions.append({
        "id": f"B{len(questions) + 1}",
        "author": f"llm ({MODEL}), random page",
        "page": number,
        "question": result["question"].strip(),
        "facts": [re.escape(quote)],
        "quote": quote,
        "quote_found_on_pages": found_on,
    })
    flag = "" if found_on == [number] else f"   <- quote on {len(found_on)} pages {found_on}"
    print(f"  p.{number:<4} {result['question'].strip()}\n          answer: \"{quote}\"{flag}")

# --- 5. draft for human review ----------------------------------------------------------------------
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({
    "pdf": PDF,
    "status": "DRAFT - review together, remove bad questions, then freeze BEFORE running any test",
    "seed": SEED,
    "picked_pages": picked,
    "dropped_pages": dropped,
    "questions": questions,
}, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\n{len(questions)} questions written to {OUT}  ({len(dropped)} pages dropped)")
