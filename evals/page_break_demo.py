"""
Step 5, measure first: how often does text continue across a page break?

Today character/recursive chunking cuts EACH PAGE separately, so a sentence that runs from the bottom of one
page onto the next becomes two broken pieces. Is that rare or common in our PDFs?

For every pair of neighbouring pages (Fast parsing = the text the app uses):
  weak sign   : the page does NOT end with . ! ? or a closing quote/bracket  (could also be a chart label or heading)
  strong sign : ...AND the next page starts with a small letter                (almost surely the same sentence)

Run from the project root:
    python -m evals.page_break_demo
"""

from pathlib import Path

from utils.parsing import fast_page_texts

PDFS = ["assets/bain_report_technology_report_2025.pdf", "assets/Atomic Habits - James Clear.pdf"]
SENTENCE_END = tuple('.!?:;…"”’)]')


def flat(text: str) -> str:
    return " ".join(text.split())


for pdf in PDFS:
    pages = {p.metadata["page"]: flat(p.text) for p in fast_page_texts(pdf)}
    pairs = [(n, n + 1) for n in pages if n + 1 in pages and pages[n] and pages[n + 1]]

    weak = [(a, b) for a, b in pairs if not pages[a].endswith(SENTENCE_END)]
    strong = [(a, b) for a, b in weak if pages[b][0].islower()]

    print("\n" + "=" * 100)
    print(f"{Path(pdf).name}   ({len(pages)} pages with text, {len(pairs)} page breaks)")
    print("=" * 100)
    print(f"  page ends mid-sentence (weak sign)        : {len(weak):>4} of {len(pairs)}  ({len(weak) / len(pairs):.0%})")
    print(f"  ...and next page starts small (strong)    : {len(strong):>4} of {len(pairs)}  ({len(strong) / len(pairs):.0%})")
    print("\n  Examples (strong sign):  ...end of page | start of next page...")
    for a, b in strong[:6]:
        print(f"    p.{a}->{b}:  ...{pages[a][-60:]!r}  |  {pages[b][:60]!r}...")
