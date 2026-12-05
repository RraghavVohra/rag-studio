"""
Sentence splitting - OLD (our regex) vs NEW (nltk Punkt) vs NEW+ (Punkt + our abbreviation list).

Why: semantic chunking embeds every sentence. A wrong cut ("U.S." / "companies spend ...") makes a
half-sentence with almost no meaning -> a noisy vector -> fake "topic changes" -> cuts in the wrong place.

Part 1: tricky sentences with the CORRECT number of sentences written next to them -> OK / WRONG per splitter.
        The last 3 are "held out": written AFTER choosing the abbreviation list, to check it works in general.
Part 2: both real PDFs (Fast parsing) -> sentence counts + where NEW+ differs from NEW (what our list changed)

NEW+ is the real split_sentences from utils/chunking.py, so this demo always tests the code the app runs.

Run from the project root:
    python -m evals.sentence_demo
The first run downloads nltk's "punkt_tab" data (a few MB) into cache/nltk. After that it works offline.
"""

import re
from pathlib import Path

import nltk

from utils.chunking import _sentence_tokenizer, split_sentences
from utils.parsing import fast_page_texts

_sentence_tokenizer()   # sets up cache/nltk (downloads punkt_tab the first time) - plain "NEW" needs it too


def prepare(text: str) -> str:
    """The same preparation for every splitter, so ONLY the cutting rule differs."""
    text = re.sub(r"\s+", " ", text).strip()        # flatten PDF line breaks
    return re.sub(r"(?:\.\s?){3,}", "… ", text)     # fix 1: dot leaders are not sentence ends


def old_split(text: str) -> list[str]:
    """Today's rule: cut after every . ! ? followed by a space."""
    return [s for s in re.split(r"(?<=[.!?])\s+", prepare(text)) if s]


def new_split(text: str) -> list[str]:
    """nltk Punkt as it comes: a small trained model that knows SOME abbreviations."""
    return nltk.sent_tokenize(prepare(text), language="english")


# NEW+ = the REAL function the app uses: Punkt + our general abbreviation list (utils/chunking.py)
SPLITTERS = {"old": old_split, "new": new_split, "new+": split_sentences}

# (text, correct number of sentences)
TRICKY = [
    ("AI leaders, e.g. Microsoft and Google, invest more than others.", 1),
    ("U.S. companies spend 22% of their budget on AI. Europe spends less.", 2),
    ("Dr. Smith presented the results. They were clear.", 2),
    ("Revenue grew by approx. 30% in 2024. Costs fell.", 2),
    ("See Fig. 3 for details. The trend is clear.", 2),
    ("The book was written by J. Clear in 2018. It became a bestseller.", 2),
    ("Version 2.5 was released in March. It is twice as fast.", 2),
    ('He said "habits compound." Then he left.', 2),
    ("Quantum Computing . . . . . . . 41 Agentic AI . . . . . . 45", 1),
    # held out
    ("Small habits, i.e. the ones you barely notice, compound over time. Others fade.", 2),
    ("We tracked sleep, diet, exercise, etc. in one table. Results came later.", 2),
    ("The method is described on pp. 34-35 of the report. It works well.", 2),
]

PDFS = ["assets/bain_report_technology_report_2025.pdf", "assets/Atomic Habits - James Clear.pdf"]


def short(text: str, n: int = 110) -> str:
    return repr(text[:n] + (" ..." if len(text) > n else ""))


# --- Part 1: tricky sentences ----------------------------------------------------------
print("\nPART 1   Tricky sentences (correct = how many sentences a human counts)")
score = dict.fromkeys(SPLITTERS, 0)
for i, (text, correct) in enumerate(TRICKY):
    if i == 9:
        print("\n   ----- held out (written after choosing the list) -----")
    print(f"\n   {short(text)}   correct: {correct}")
    for name, split in SPLITTERS.items():
        pieces = split(text)
        ok = len(pieces) == correct
        score[name] += ok
        print(f"     {name.upper():<4} {'OK   ' if ok else 'WRONG'} {len(pieces)} -> {pieces}")
print("\n   Score:  " + "   ".join(f"{name.upper()} {s}/{len(TRICKY)}" for name, s in score.items()))

# --- Part 2: real PDFs -------------------------------------------------------------------
print("\nPART 2   Real PDFs (Fast parsing)")
for pdf in PDFS:
    found = {name: [] for name in SPLITTERS}
    for page in fast_page_texts(pdf):
        for name, split in SPLITTERS.items():
            found[name] += split(page.text)

    new_set = set(found["new"])
    changed = [s for s in found["new+"] if s not in new_set]   # sentences our list joined differently
    print(f"\n   {Path(pdf).name}")
    print("     sentences:  " + "   ".join(f"{name.upper()} {len(s):,}" for name, s in found.items()))
    print(f"     {len(changed)} sentences changed by our abbreviation list (NEW+ version shown):")
    for sentence in changed[:8]:
        print(f"       {short(sentence, 150)}")
