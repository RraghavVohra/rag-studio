# RAG Studio

Ask questions about your own PDFs and get answers with page numbers.

RAG Studio is a web app where you choose every step of the RAG pipeline yourself (parsing, chunking, embeddings, reranking) and then chat with your documents. It is written in plain Python, without LangChain or LlamaIndex, so every step can be read and changed.

![Settings page](docs/settings.png)

## How it works

```mermaid
flowchart LR
    subgraph Build["Build (once per document)"]
        A[PDF] --> B[Parse] --> C[Chunk] --> D[Embed] --> E[(ChromaDB)]
    end
    subgraph Ask["Ask (per question)"]
        F[Question] --> G[Split if it has<br/>several parts] --> H[Search<br/>top 10] --> I[Rerank<br/>best 3] --> J[LLM answer<br/>with page numbers]
    end
    E --> H
```

The LLM may only use the text that was found. If the answer is not there, it is told to say so.

| Step | Options (default in bold) |
|---|---|
| Parsing | **PyMuPDF + cleaning rules**, Docling (tables, columns, scanned PDFs) |
| Charts and tables | **off**, or described by a vision model |
| Chunking | page-wise, character, **recursive (100 tokens, 30 overlap)**, semantic |
| Embeddings | **OpenAI text-embedding-3-small**, or local: MiniLM, BGE small/base, E5, MPNet |
| Question splitting | **on**, off |
| Reranking | **ms-marco MiniLM (local)**, BGE (local), Cohere, off |

## What I measured

Most defaults come from a test, with the pass rule written down before running it. The main test set has 49 questions on two documents: a 77-page business report and a 285-page book. A question passes only if **every** fact it needs is in the 3 chunks sent to the LLM.

| Question | Result | Decision |
|---|---|---|
| Recursive or semantic chunking? | A tie over 6 runs. Recursive sends about half the text and builds up to 4x faster | Recursive is the default |
| Does splitting two-part questions help? | 10 of 15 pass instead of 5. The 49 normal questions stay at 41 | Added |
| Is a free reranker good enough? | Local search: 37 without reranker, 40 with ms-marco, 40 with Cohere. OpenAI search: 43, 41, 43 | ms-marco is the default |
| Does hybrid search (BM25 + dense) help? | 41 instead of 40, and the rule needed +3 | Not added |
| Should chunks continue onto the next page? | Failed the rule set before the test | Not added |

With OpenAI embeddings, reranking showed no gain in this test. It stays on because the local search (BGE small) gained 3 questions, and one default for everyone is simpler.

The full log, including mistakes and dead ends, is in [notes.txt](notes.txt). The test scripts are in [evals/](evals/).

## Run it

You need Python (developed with 3.13) and an OpenAI API key.

```bash
git clone https://github.com/RraghavVohra/rag-studio.git
cd rag-studio
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your key. Then:

```bash
python main.py
```

Open http://localhost:8002, upload a PDF and press **Build pipeline**. Local models are downloaded the first time they are used.

**Privacy:** with the default settings, the text of your PDF and your questions are sent to OpenAI. With local embeddings and image descriptions off, indexing stays on your computer, but the best chunks still go to OpenAI to write the answer.

## Known limits

- **Answer quality is not measured yet.** The tests check whether the right text reaches the LLM, not what it writes.
- **No chat memory.** A follow-up like "What should they do first?" is searched without the earlier question.
- The test set is small: 2 documents, 49 normal questions and 15 two-part questions.
- 5 of the 15 two-part questions still fail.
- There is no limit on file size, and pipelines are lost when the server restarts. It is made for local use, not for a public server.

**Next:** follow-up questions, then an answer-quality test.

## Project structure

```
main.py       FastAPI server
utils/        one file per pipeline step (parsing, chunking, embedding, ...)
frontend/     web page (plain HTML, CSS, JavaScript)
evals/        tests and small demos
notes.txt     learning and decision log
```

The two test documents are copyrighted, so they are not included. To run the evals on the report, put your own copy of Bain's *Technology Report 2025* at `assets/bain_report_technology_report_2025.pdf`. The questions about the book are not included either.
