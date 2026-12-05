"""
Step 3b check - chunk sizes in TOKENS for character + recursive chunking (Bain, MiniLM).

Part 1: old setting 500/150 CHARACTERS vs new 100/30 TOKENS -> real token sizes, how many chunks are too big
Part 2: is every new chunk an exact piece of the page text? (capitals, spacing kept)
Part 3: a size bigger than the model reads (1000) is lowered automatically -> nothing cut off

Only counts tokens (no embedding) -> free and fast.
Run from the project root:
    python -m evals.size_demo
"""

from statistics import mean

from transformers.utils import logging as hf_logging

from utils.chunking import character_chunking, recursive_chunking
from utils.embedding import SentenceTransformerEmbedder
from utils.parsing import fast_page_texts
from utils.pipeline import ChunkingConfig, split_pages

hf_logging.set_verbosity_error()   # hide "sequence is longer than ..." warnings: here we only COUNT tokens

PDF = "assets/bain_report_technology_report_2025.pdf"
pages = fast_page_texts(PDF)
embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
overhead = embedder.count_tokens("")   # the model's own start/end tokens (MiniLM: 2)


def report(name, chunks, limit=None):
    tokens = [embedder.count_tokens(c.text) - overhead for c in chunks]   # tokens of the TEXT itself
    chars = [len(c.text) for c in chunks]
    line = (f"   {name:<30}{len(chunks):>5} chunks   tokens min {min(tokens):>4} avg {mean(tokens):>4.0f} "
            f"max {max(tokens):>4}   chars {min(chars)}-{max(chars)}")
    if limit:
        line += f"   over {limit}: {sum(t > limit for t in tokens)}"
    print(line)


# --- Part 1: old (characters) vs new (tokens) ----------------------------------------------
print(f"\nPART 1   Same PDF, old size in CHARACTERS vs new size in TOKENS  (MiniLM, overhead {overhead} tokens)")
old_char = [c for p in pages for c in character_chunking(p.text, 500, 150)]
old_rec = [c for p in pages for c in recursive_chunking(p.text, 500, 150)]
new_char = split_pages(pages, ChunkingConfig(strategy="character-wise", chunk_size=100, overlap=30), embedder)
new_rec = split_pages(pages, ChunkingConfig(strategy="recursive", chunk_size=100, overlap=30), embedder)
report("OLD character 500/150 chars", old_char)
report("OLD recursive 500/150 chars", old_rec)
report("NEW character 100/30 tokens", new_char, 100)
report("NEW recursive 100/30 tokens", new_rec, 100)
print("   -> old: the same '500' gives very different token sizes. new: token sizes are controlled,")
print("      the CHARACTER length now varies instead (numbers/charts need more tokens per character).")

# --- Part 2: original text kept? -------------------------------------------------------------
print("\nPART 2   Is every new chunk an exact piece of its page text?")
page_text = {p.metadata["page"]: p.text for p in pages}
for name, chunks in (("character", new_char), ("recursive", new_rec)):
    not_found = sum(c.text not in page_text[c.metadata["page"]] for c in chunks)
    print(f"   {name:<10} {not_found} of {len(chunks)} chunks are NOT found in the page text  (should be 0)")
example = new_char[1]
print(f"   example (character, page {example.metadata['page']}): {example.text[:160]!r} ...")

# --- Part 3: size bigger than the model reads ---------------------------------------------------
limit = embedder.max_tokens - overhead
print(f"\nPART 3   Ask for size 1000 / overlap 300 - MiniLM reads only {embedder.max_tokens} tokens ({limit} of text)")
big = split_pages(pages, ChunkingConfig(strategy="recursive", chunk_size=1000, overlap=300), embedder)
report("recursive, asked 1000/300", big, limit)
print(f"   -> over {limit} should be 0: the size was lowered, nothing is cut off")
