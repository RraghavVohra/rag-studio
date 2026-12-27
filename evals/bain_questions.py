"""
The 22 Bain report questions (shared by evals/chunking_eval.py and evals/reranker_eval.py).

(question, answer phrase as regex, where the answer sits)
  top / middle / end = position on the page,  chart = text from a figure,  paraphrase = different words than the report
Note: written by the AI coding assistant that also built the pipeline (bias risk) -> the book test
(evals/data/atomic_habits_questions*.json) adds 10 questions written by the user + 17 from random pages.
"""

PDF = "assets/bain_report_technology_report_2025.pdf"

QUESTIONS = [
    ("How much annual revenue is needed to fund new data centers by 2030?", r"\$2 trillion in annual revenue", "top"),
    ("How much is OpenAI valued at?", r"\$300 billion", "middle"),
    ("How much has China invested in semiconductor manufacturing since 2019?", r"250 billion in semiconductor", "top"),
    ("How much unspent capital do tech-focused private equity funds have?", r"\$476 billion", "paraphrase"),
    ("What share of value creation since 2010 came from revenue growth?", r"53% of the total value", "middle"),
    ("How quickly did the price of OpenAI's o3 model fall?", r"dropped 80%", "paraphrase"),
    ("How much global compute capacity could AI need by 2030?", r"200 gigawatts", "top"),
    ("How much venture capital did humanoid robots attract in 2024?", r"\$2\.5 billion", "middle"),
    ("How big is the market for quantum computing hardware and services today?", r"less than \$1 billion", "middle"),
    ("What percentage of tech leaders have a plan for quantum cybersecurity risk?", r"only 9%", "chart"),
    ("How much of their time do salespeople actually spend selling?", r"25% of their time", "end"),
    ("How much old or inaccurate content may need to be removed before using AI?", r"as much as 80%", "middle"),
    ("What share of the time from idea to product launch is spent writing and testing code?", r"25% to 35%", "top"),
    ("What productivity gains come from combining generative AI with end-to-end process redesign?", r"25% to 30%", "middle"),
    ("How should software companies change their pricing for AI agents?", r"outcome-based|based on outcomes", "end"),
    ("What share of North American private equity deals went to technology in 2025?", r"22%", "chart"),
    ("How fast is AI compute demand growing each year?", r"4\.5x", "chart"),
    ("Who is the Senior Operations Analyst credited in the report?", r"Raghav Sharma", "end"),
    ("How many employees does Mistral have?", r"fewer than 500 employees", "end"),
    ("Is the development of new quantum algorithms speeding up or slowing down?", r"QA development has slowed", "end"),
    ("What is still holding back humanoid robots in handling objects?", r"fine-motor control", "end"),
    ("How should leaders reassure engineers about AI coding tools?", r"not a replacement", "end"),
]
