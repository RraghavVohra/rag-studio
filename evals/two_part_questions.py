"""
15 two-part questions on the Bain report (Goal 7). Each one asks about TWO chapters.

(question, (fact of part 1 as regex, page), (fact of part 2 as regex, page))
A question counts as found only if BOTH facts are found. Pages are PDF pages, like in the app.

How they were made: a script picked 15 random pairs of pages from different chapters (seed 2028); the AI coding
assistant then wrote one question per pair, WITHOUT running any search. Bias risk: written by the same assistant
that builds the pipeline -> the user checks them. Freeze them before the first test run.

Check the facts (no search):  python -m evals.two_part_questions
"""
import re

QUESTIONS = [
    ("Which standard did Anthropic create for AI agents, and what is the name of Cognition's AI software engineer?",
     (r"Anthropic.s Model Context Protocol", 30), (r"named Devin", 65)),
    ("How should supply chains change beyond moving production out of China, and how much human oversight should AI agents have for now?",
     (r"must be regionalized, flexible, and built for continued political volatility", 16), (r"human-in-the-loop oversight", 56)),
    ("What adds uncertainty for the most valuable tech companies, and which company is a good model as a secure hub for human and AI workflows?",
     (r"Geopolitics, regulation, quantum, and agentic AI add uncertainty", 6), (r"Workday.s positioning as a secure hub", 31)),
    ("What do companies have to rethink to get the full value of agentic AI, and which built-in feature do buyers of industry-specific software want?",
     (r"requires rethinking systems, data, and governance", 70), (r"integrated payments capabilities", 21)),
    ("How much data center capacity does Saudi Arabia's Humain plan, and what kind of agents are Level 1 of agentic AI?",
     (r"combined capacity of 500 megawatts", 15), (r"LLM-powered information retrieval agents", 52)),
    ("How much did AI leaders improve their EBITDA, and what has slowed the deal market since April?",
     (r"improve EBITDA by 10% to 25%", 4), (r"tariff-related uncertainties and geopolitical tensions", 17)),
    ("What could happen to routine digital tasks in three years, and will quantum computers replace classical computers?",
     (r"AI agent plus application programming interface", 25),
     (r"will not replace classical computing|augment, not replace, classical computing", 47)),
    ("How many AI use cases are there across the sales life cycle, and which guardrails does agentic AI need from the start?",
     (r"25 use cases", 60), (r"observability, security, governance, and controls", 75)),
    ("What do humanoid robots need besides good technology to succeed, and how many software firms have rolled out generative AI tools?",
     (r"clear regulatory pathways, rigorous safety and certification regimes, workforce acceptance, and perhaps most important, public trust", 41), (r"Two out of three software firms", 64)),
    ("How much market value could quantum computing unlock, and how much can AI improve win rates in sales?",
     (r"\$250 billion of market value|\$250 billion impact", 44),
     (r"30% or better improvement in win rates|30% increase in win rates", 57)),
    ("When will vendors deliver more capable AI agents for sales, and how can companies protect data from quantum computers?",
     (r"next 6 to 18 months", 59), (r"\(PQC\) can protect data|PQC is becoming a necessity|PQC-\s?enabled solutions", 43)),
    ("How much has Nvidia's market value grown since January 2023, and what share of technology spending could go to basic capabilities for AI agents?",
     (r"up more than 800%", 8), (r"5% to 10% of technology spending", 74)),
    ("What happens if you automate a mediocre sales process, and who should own specialized capabilities in an agentic AI architecture?",
     (r"only accelerates mediocre outcomes", 63), (r"Business domains should own capabilities", 72)),
    ("How much of quantum computing's market value is in machine learning, and where should companies start their AI pilots in sales?",
     (r"about \$150 billion", 45), (r"front end of the sales life cycle", 62)),
    ("Where will humanoid robots be used first, and what share of global semiconductor capacity does China have?",
     (r"Controlled environments such as industrial, portions of retail, and select service environments", 38), (r"roughly 20% of global capacity", 13)),
]


def check() -> None:
    """Every fact must be on its page AND complete inside at least one chunk."""
    from evals.bain_questions import PDF
    from evals.hybrid_demo import MODEL
    from utils.pipeline import PipelineConfig, chunk_pdf, make_embedder

    chunks = [(c.metadata["page"], re.sub(r"\s+", " ", c.text))
              for c in chunk_pdf(PDF, PipelineConfig(), make_embedder(MODEL))]
    problems = 0
    for number, (question, *facts) in enumerate(QUESTIONS, start=1):
        print(f"\nT{number}. {question}")
        for fact, page in facts:
            pages = sorted({p for p, text in chunks if re.search(fact, text)})
            ok = page in pages
            problems += not ok
            print(f"    {'ok     ' if ok else 'PROBLEM'} p.{page}: {fact}   (chunks with it: pages {pages})")
    print(f"\n{len(QUESTIONS)} questions, {problems} problems")


if __name__ == "__main__":
    check()
