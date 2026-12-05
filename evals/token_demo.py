"""
Characters per token - is our "1 token = 4 characters" estimate right?

Embedding models read TOKENS (word pieces), not characters. Longer text is silently cut off
(MiniLM after 256 tokens, BGE after 512). Today chunk sizes are in CHARACTERS and fix 3 guesses
"4 characters per token". This demo measures how good that guess is.

Part 1: four kinds of text -> characters per token, per tokenizer (+ how MiniLM cuts a number sentence)
Part 2: every page of both PDFs -> average characters per token + the 5 pages furthest from 4
Part 3: our app default (recursive, 500 characters) -> how many TOKENS are those chunks really?

Only counts tokens (no embedding) -> free and fast.
Run from the project root:
    python -m evals.token_demo
The first run downloads OpenAI's token list (a few MB) into cache/tiktoken. After that it works offline.
"""

import os
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / "cache" / "tiktoken"))   # must be set BEFORE using tiktoken

import tiktoken
from transformers.utils import logging as hf_logging

from utils.chunking import recursive_chunking
from utils.embedding import load_sentence_transformer
from utils.parsing import fast_page_texts

hf_logging.set_verbosity_error()   # hide "sequence is longer than 256" warnings: here we only COUNT tokens

PDFS = ["assets/bain_report_technology_report_2025.pdf", "assets/Atomic Habits - James Clear.pdf"]

# Each embedding model counts with ITS OWN tokenizer (the same one it uses to read).
minilm = load_sentence_transformer("all-MiniLM-L6-v2").tokenizer
bge = load_sentence_transformer("BAAI/bge-small-en-v1.5").tokenizer
openai_enc = tiktoken.encoding_for_model("text-embedding-3-small")   # = "cl100k_base"

COUNTERS = {
    "MiniLM": lambda text: len(minilm(text, add_special_tokens=False)["input_ids"]),
    "BGE small": lambda text: len(bge(text, add_special_tokens=False)["input_ids"]),
    "OpenAI": lambda text: len(openai_enc.encode(text)),
}

EXAMPLES = {
    "plain English": "Small habits compound over time, and the results are often surprising to people.",
    "numbers": "Revenue grew 22% to $1.2B in FY2025 (vs. $984M in 2024), a 3.4x jump since 2021.",
    "chart labels": "2019 2020 2021 2022 2023 2024 2025 0% 10% 20% 30% 40% 50% $0 $250B $500B",
    "names / jargon": "Nvidia, Alphabet, Anthropic and xAI raised $40B for GPU clusters and LLM inference.",
}

# --- Part 1: kinds of text ----------------------------------------------------------------
print("\nPART 1   Characters per token by kind of text   (our estimate: 4.0)")
print(f"   {'':<16}{'chars':>6}" + "".join(f"{name:>16}" for name in COUNTERS))
for kind, text in EXAMPLES.items():
    cells = []
    for count in COUNTERS.values():
        tokens = count(text)
        cells.append(f"{tokens} tok = {len(text) / tokens:.1f}")   # e.g. "20 tok = 4.1" chars per token
    print(f"   {kind:<16}{len(text):>6}" + "".join(f"{cell:>16}" for cell in cells))

print("\n   How MiniLM cuts the 'numbers' sentence ('##' = continues the previous piece):")
print("   " + " | ".join(minilm.tokenize(EXAMPLES["numbers"])))

# --- Part 2: real pages -------------------------------------------------------------------
print("\nPART 2   Characters per token on every page (Fast parsing)")
bain_pages = None
for pdf in PDFS:
    pages = [p for p in fast_page_texts(pdf) if len(p.text) >= 200]   # skip near-empty pages
    if bain_pages is None:
        bain_pages = pages
    print(f"\n   {Path(pdf).name}  ({len(pages)} pages with text)")
    for name, count in COUNTERS.items():
        values = [len(p.text) / count(p.text) for p in pages]
        print(f"     {name:<10} avg {mean(values):.1f}   lowest {min(values):.1f}   highest {max(values):.1f}")

    ratios = sorted(((len(p.text) / COUNTERS["MiniLM"](p.text), p) for p in pages), key=lambda x: x[0])
    print("     5 lowest pages for MiniLM (fewest characters per token = most tokens per character):")
    for ratio, page in ratios[:5]:
        preview = " ".join(page.text.split())[:80]
        print(f"       p.{page.metadata['page']:<4} {ratio:.1f}   {preview!r}")

# --- Part 3: what "500 characters" really means ----------------------------------------------
print("\nPART 3   App default: recursive, 500 characters, overlap 150 (Bain) -> real size in TOKENS")
chunks = [c for page in bain_pages for c in recursive_chunking(page.text, 500, 150)]
print(f"   {len(chunks)} chunks, {min(len(c.text) for c in chunks)}-{max(len(c.text) for c in chunks)} characters")
for name, count in COUNTERS.items():
    tokens = [count(c.text) for c in chunks]
    print(f"     {name:<10} min {min(tokens):>4}   avg {mean(tokens):>5.0f}   max {max(tokens):>4} tokens")
print("   -> the SAME setting '500' gives chunks of very different real size")
