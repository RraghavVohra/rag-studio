"""
Chunking module for our modular RAG pipeline.

Every chunking strategy returns the same thing: a list of `Chunk` objects.
That way the rest of the pipeline (embedding, retrieval, ...) doesn't care
which strategy produced the chunks.
"""

import re
import string
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from pypdf import PdfReader


# ---------------------------------------------------------------------------
# Common data structure
# ---------------------------------------------------------------------------


#  here we have not used @dataclass decorator hence we have to write constructor
#  whenevr you create an object consytructor is needed, eitther you write one constructor or python will intialize its own constructor
# class Chunk:
    # def __init__(self,text,metadata):
    #     self.text = text
    #     self.metadata = metadata  
        

    # def __init__(self):
    #     return


@dataclass
class Chunk:
    text: str                                      # the actual chunk content
    metadata: dict = field(default_factory=dict)   # e.g. strategy, position, page


# ---------------------------------------------------------------------------
# Strategy 1: Character-wise chunking
# ---------------------------------------------------------------------------

def character_chunking(text: str, chunk_size: int = 200, overlap: int = 50, token_offsets=None) -> list[Chunk]:
    """
    Split text into fixed-size pieces of `chunk_size` characters.
    Consecutive chunks share `overlap` characters so that a sentence cut
    at a boundary still appears whole in at least one chunk.

    Step 3b: token_offsets = a function giving the (start, end) position of every TOKEN (embedder.token_offsets).
    Given -> chunk_size / overlap count TOKENS (like LangChain's TokenTextSplitter). The chunk is still cut
    out of the ORIGINAL text, so capitals and spacing stay exactly as in the PDF.
    Not given -> characters, exactly as before.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    # The units we count: every character, or every token
    spans = token_offsets(text) if token_offsets else [(i, i + 1) for i in range(len(text))]

    chunks = []
    step = chunk_size - overlap   # how far we move forward each time

    for first in range(0, len(spans), step):
        last = min(first + chunk_size, len(spans)) - 1      # last unit in this chunk
        start, end = spans[first][0], spans[last][1]        # -> character positions in the text

        chunks.append(Chunk(
            text=text[start:end],
            metadata={"strategy": "character-wise", "chunk_id": len(chunks), "start": start, "end": end},
        ))

        if last == len(spans) - 1:   # last chunk reached the end of the text
            break

    return chunks


# ---------------------------------------------------------------------------
# Strategy 2: Page-wise chunking
# ---------------------------------------------------------------------------

def page_chunking(pdf_path: str) -> list[Chunk]:
    """
    One chunk per PDF page.
    Simple and keeps the page number, which is great for citations
    ("answer found on page 3"). Downside: pages can be very long or very
    short, and a paragraph spanning two pages gets split.
    """
    reader = PdfReader(pdf_path)
    chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()

        if not text:   # skip blank / image-only pages
            continue

        chunks.append(Chunk(
            text=text,
            metadata={"strategy": "page-wise", "chunk_id": len(chunks), "page": page_number, "source": Path(pdf_path).name},
        ))

    return chunks


# ---------------------------------------------------------------------------
# Strategy 3: Recursive chunking
# ---------------------------------------------------------------------------
#
# Character chunking cuts blindly every N characters, often mid-word.
# Recursive chunking tries the "nicest" place to cut first, and only falls
# back to uglier cuts when a piece is still too big:
#
#     paragraphs ("\n\n")  ->  lines ("\n")  ->  sentences (". ")  ->  words (" ")  ->  characters ("")
#
# Then the small pieces are glued back together into chunks of up to
# `chunk_size` characters, with `overlap` characters repeated between chunks.
# (This is the same idea as LangChain's RecursiveCharacterTextSplitter.)

RECURSIVE_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_into_pieces(text: str, chunk_size: int, separators: list[str], length=len) -> list[str]:
    """Cut `text` into pieces that are each <= chunk_size, using the nicest separator possible.
    length = how size is measured: len (characters) or a token counter (step 3b)."""
    if length(text) <= chunk_size:
        return [text]

    # Find the first separator that actually appears in the text
    for i, separator in enumerate(separators):
        if separator == "":   # last resort (one "word" bigger than a chunk, e.g. a long URL): hard cut
            # every chunk_size characters - also safe for tokens: a token is at least 1 character
            return [text[start:start + chunk_size] for start in range(0, len(text), chunk_size)]
        if separator in text:
            remaining_separators = separators[i + 1:]
            break

    # Split, keeping the separator at the end of each part (so no text is lost)
    parts = text.split(separator)
    parts = [part + separator for part in parts[:-1]] + [parts[-1]]

    pieces = []
    for part in parts:
        if length(part) <= chunk_size:
            pieces.append(part)
        else:   # this part is still too big -> split it with the NEXT separator
            pieces.extend(_split_into_pieces(part, chunk_size, remaining_separators, length))
    return pieces


def _merge_pieces(pieces: list[str], chunk_size: int, overlap: int, length=len) -> list[str]:
    """Glue small pieces together into chunks of up to chunk_size, repeating ~overlap (characters or tokens).
    We measure the REAL joined text each time: with len that is the same as adding up the pieces,
    with tokens it is exact (tokens of "a" + tokens of "b" is not always tokens of "ab")."""
    chunks = []
    current = []   # pieces in the chunk we are building

    def size(parts):
        return length("".join(parts))

    for piece in pieces:
        if current and size(current + [piece]) > chunk_size:   # adding this piece would overflow
            chunks.append("".join(current))
            # Keep the last few pieces (up to `overlap`) as the start of the next chunk
            while current and (size(current) > overlap or size(current + [piece]) > chunk_size):
                current.pop(0)
        current.append(piece)

    if current:
        chunks.append("".join(current))
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def recursive_chunking(text: str, chunk_size: int = 500, overlap: int = 50, length_function=len) -> list[Chunk]:
    """length_function: len = sizes in characters (default, as before); a token counter = sizes in tokens (step 3b)."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    pieces = _split_into_pieces(text, chunk_size, RECURSIVE_SEPARATORS, length_function)
    return [
        Chunk(text=piece, metadata={"strategy": "recursive", "chunk_id": i})
        for i, piece in enumerate(_merge_pieces(pieces, chunk_size, overlap, length_function))
    ]


# ---------------------------------------------------------------------------
# Strategy 4: Semantic chunking
# ---------------------------------------------------------------------------
#
# All strategies above cut by SIZE. Semantic chunking cuts by MEANING:
#
#   1. split the text into sentences
#   2. embed every sentence (together with its neighbours, to reduce noise)
#   3. compare each sentence with the next one: distance = 1 - cosine similarity
#   4. a BIG jump in distance = the topic changed -> start a new chunk there
#
# "Big" is relative to the document: we cut wherever the distance is in the
# top (100 - breakpoint_percentile)% of all distances. So percentile 90 =
# cut at the 10% biggest topic changes. Lower percentile = more, smaller chunks.
#
# Guard rails: never make a chunk shorter than min_chunk_size (one-line chunks
# have too little context), never longer than max_chunk_size (the embedder
# would cut it off), and always cut at a page boundary (so page citations stay correct).

# Sentence splitter = nltk Punkt (step 2). The old regex cut after EVERY ". " -> "U.S." / "e.g." / "Dr."
# became fake sentence ends. Punkt is a small trained model that knows abbreviations, initials and quotes.
# Out of the box it still missed e.g. / approx. / Fig. / initials -> we add a GENERAL English list
# (evals/sentence_demo.py: old regex 2/12, Punkt 5/12, Punkt + this list 12/12).
NLTK_DIR = Path(__file__).resolve().parents[1] / "cache" / "nltk"
EXTRA_ABBREVIATIONS = {   # Punkt's format: lowercase, without the final dot
    # Latin / common
    "e.g", "i.e", "etc", "vs", "approx", "ca", "cf",
    # documents
    "fig", "figs", "no", "p", "pp", "vol", "ch", "sec", "eq", "ref",
    # titles / companies
    "mr", "mrs", "ms", "dr", "prof", "jr", "sr", "st", "inc", "ltd", "co", "corp",
} | set(string.ascii_lowercase)
# Single letters = initials ("J. Clear", "Christopher J. Bryan"). Trade-off: a sentence that really ends in one
# letter ("...gets an X. As time...") is joined to the next one. A wrong JOIN keeps two whole sentences together;
# a wrong SPLIT makes a meaningless fragment ("Christopher J.") -> the join is the smaller error.


@lru_cache(maxsize=1)   # build it once, then reuse
def _sentence_tokenizer():
    import nltk   # imported here, not at the top: only loaded when semantic chunking actually runs
    from nltk.tokenize.punkt import PunktTokenizer

    if str(NLTK_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(NLTK_DIR))
    try:
        nltk.data.find("tokenizers/punkt_tab/english/")
    except LookupError:   # first time only: download the model data (a few MB) into cache/nltk
        nltk.download("punkt_tab", download_dir=str(NLTK_DIR), quiet=True)

    tokenizer = PunktTokenizer("english")
    tokenizer._params.abbrev_types.update(EXTRA_ABBREVIATIONS)
    return tokenizer


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()   # PDFs put line breaks mid-sentence; flatten them
    # Fix 1 (kept as a safety net - Punkt doesn't know them either): table-of-contents "dot leaders"
    # ("Quantum Computing . . . . . 41") are NOT sentence ends. Turn 3+ dots into one "…".
    text = re.sub(r"(?:\.\s?){3,}", "… ", text)
    return _sentence_tokenizer().tokenize(text)


SEMANTIC_MAX_CHARS = 1500   # QUALITY cap for every model: bigger chunks mix too many topics


def _split_long_sentence(sentence: str, fits) -> list[str]:
    """
    Step 4: a "sentence" the model can't read in one go (e.g. chart labels with no full stops,
    Bain p.53 = 343 tokens for MiniLM's 256) is cut into word pieces, each as big as still fits.
    Normal sentences come back unchanged. (Same idea as LlamaIndex's SentenceSplitter: sentences first,
    smaller pieces only when a sentence is too long.) A single word longer than the model limit can't be helped.
    """
    if fits(sentence):
        return [sentence]
    pieces, current = [], []
    for word in sentence.split(" "):   # split_sentences already flattened all whitespace to single spaces
        if current and not fits(" ".join(current + [word])):
            pieces.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def semantic_chunking(
    pages: list[Chunk],
    embedder,
    breakpoint_percentile: int = 90,
    min_chunk_size: int = 200,
    max_chunk_size: int = SEMANTIC_MAX_CHARS,
    batch_size: int = 100,
) -> list[Chunk]:
    """
    Takes PAGE chunks (from page_chunking) instead of raw text, because it
    works across the whole document: "big jump" is judged against all of
    its sentences, not just one page.
    """
    # 0. Two size limits:
    #    - max_chunk_size (characters) = quality: one chunk should hold one topic
    #    - embedder.max_tokens (TOKENS) = the model must READ the whole chunk, else the end is silently cut off.
    #      Step 3: counted with the model's OWN tokenizer. Before, we guessed 4 chars/token - but chart text
    #      has ~2.4 chars/token, so chart chunks were cut off (evals/token_demo.py).
    def fits(text: str) -> bool:
        return embedder.count_tokens(text) <= embedder.max_tokens

    # 1. Sentences, remembering which page each one came from.
    #    Step 4: a sentence too long for the model is first cut into pieces that fit.
    sentences, page_of = [], []
    for page in pages:
        for sentence in split_sentences(page.text):
            for piece in _split_long_sentence(sentence, fits):
                sentences.append(piece)
                page_of.append(page.metadata["page"])
    if not sentences:
        return []
    source = pages[0].metadata.get("source")

    # 2. Embed each sentence together with its neighbours on the same page.
    #    A single short sentence ("See Figure 2.") has a noisy vector; a window of 3 is far more stable.
    windows = []
    for i in range(len(sentences)):
        neighbours = [sentences[j] for j in (i - 1, i, i + 1)
                      if 0 <= j < len(sentences) and page_of[j] == page_of[i]]
        windows.append(" ".join(neighbours))

    vectors = []
    for start in range(0, len(windows), batch_size):   # batches keep API requests small
        vectors.extend(embedder.embed(windows[start:start + batch_size]))
    vectors = np.array(vectors)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    # 3. distances[i] = how different sentence i is from sentence i+1
    distances = 1 - np.sum(vectors[:-1] * vectors[1:], axis=1)
    threshold = np.percentile(distances, breakpoint_percentile) if len(distances) else 1.0

    # 4. Walk through the sentences and cut where the topic jumps
    chunks = []

    def close_chunk(sentence_list, page):
        text = " ".join(sentence_list)
        # A tiny leftover (e.g. the last short sentence before a page break) has too little
        # context to be useful on its own -> glue it onto the previous chunk of the same page,
        # but only if the result still fits in the model (exact check, no more 200-char safety margin).
        if len(text) < min_chunk_size and chunks and chunks[-1].metadata["page"] == page:
            merged = chunks[-1].text + " " + text
            if fits(merged):
                chunks[-1].text = merged
                return
        chunks.append(Chunk(
            text=text,
            metadata={"strategy": "semantic", "chunk_id": len(chunks), "page": page, "source": source},
        ))

    current = [sentences[0]]
    current_length = len(sentences[0])
    for i in range(1, len(sentences)):
        new_page = page_of[i] != page_of[i - 1]
        topic_changed = distances[i - 1] > threshold and current_length >= min_chunk_size
        too_long = (current_length + 1 + len(sentences[i]) > max_chunk_size          # quality cap
                    or not fits(" ".join(current + [sentences[i]])))                # model can't read it all

        if new_page or topic_changed or too_long:
            close_chunk(current, page_of[i - 1])
            current, current_length = [], 0

        current.append(sentences[i])
        current_length += len(sentences[i]) + (1 if current_length else 0)

    close_chunk(current, page_of[-1])
    return chunks


# ---------------------------------------------------------------------------
# Quick manual check (run: python utils/chunking.py)
# ---------------------------------------------------------------------------

# if __name__ == "__main__":
    # sample_text = (
    #     "Retrieval-Augmented Generation (RAG) combines a retriever with a language model. "
    #     "First, documents are split into chunks. Then each chunk is converted into an embedding. "
    #     "At query time, the most relevant chunks are retrieved and passed to the LLM as context. "
    #     "Good chunking is important because it decides what information the LLM gets to see."
    # )

    # print("=" * 60)
    # print("CHARACTER CHUNKING  (chunk_size=100, overlap=20)")
    # print("=" * 60)
    # print(f"Input length: {len(sample_text)} characters\n")

    # chunks = character_chunking(sample_text, chunk_size=100, overlap=20)
    # print(f"Number of chunks: {len(chunks)}\n")

    # for chunk in chunks:
    #     print(f"--- Chunk {chunk.metadata['chunk_id']} "
    #           f"[{chunk.metadata['start']}:{chunk.metadata['end']}] "
    #           f"({len(chunk.text)} chars) ---")
    #     print(repr(chunk.text))
    #     print()

    # -------------------------------------------------------------------
    # pdf_path = Path(__file__).parent.parent / "assets" / "bain_report_technology_report_2025.pdf"

    # print("=" * 60)
    # print(f"PAGE-WISE CHUNKING  ({pdf_path.name})")
    # print("=" * 60)

    # chunks = page_chunking(str(pdf_path))
    # print(f"Number of chunks: {len(chunks)}\n")

    # for chunk in chunks:
    #     if chunk.metadata['page']>4:
    #         break

    #     print(f"--- Chunk {chunk.metadata['chunk_id']} "
    #           f"(page {chunk.metadata['page']} of {chunk.metadata['source']}, "
    #           f"{len(chunk.text)} chars) ---")
    #     print(chunk.text)
    #     print()
