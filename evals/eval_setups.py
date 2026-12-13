"""
Chunking setups shared by every eval (evals/chunking_eval.py = Bain, evals/book_eval.py = Atomic Habits),
so both tests always compare exactly the same settings.

Sizes are TOKENS of the embedding model (step 3b), overlap = 30% of the size (fix 5).
254 = the most MiniLM can read (256 - 2 own tokens).
"""

from utils.pipeline import ChunkingConfig

SETUPS = {
    "page-wise":     ChunkingConfig(strategy="page-wise"),
    "character 100": ChunkingConfig(strategy="character-wise", chunk_size=100, overlap=30),   # naive baseline
    "recursive 64":  ChunkingConfig(strategy="recursive", chunk_size=64, overlap=20),
    "recursive 100": ChunkingConfig(strategy="recursive", chunk_size=100, overlap=30),        # app default for recursive
    "recursive 128": ChunkingConfig(strategy="recursive", chunk_size=128, overlap=40),
    "recursive 200": ChunkingConfig(strategy="recursive", chunk_size=200, overlap=60),
    "recursive 254": ChunkingConfig(strategy="recursive", chunk_size=254, overlap=76),        # MiniLM's maximum
    "semantic 80":   ChunkingConfig(strategy="semantic", breakpoint_percentile=80),           # app default
    "semantic 90":   ChunkingConfig(strategy="semantic", breakpoint_percentile=90),
    "semantic 95":   ChunkingConfig(strategy="semantic", breakpoint_percentile=95),
}
