# DocLens: Multimodal Document and Report Analyst

A system where you upload PDFs (financial reports, invoices, scanned documents) and ask natural-language questions.  
DocLens extracts text, tables, and charts/images, stores structured data in a database, and answers questions with **cited sources**.

---

## Architecture

```mermaid
flowchart TD
    subgraph UI ["Streamlit Frontend"]
        UPLOAD["Upload PDFs"]
        ASK["Ask Questions"]
        RESULTS["Answer + Citations + Show My Work"]
    end

    subgraph API ["FastAPI Backend"]
        EP_UPLOAD["POST /upload"]
        EP_STATUS["GET /status/{id}"]
        EP_ASK["POST /ask"]
    end

    subgraph INGESTION ["Ingestion Pipeline"]
        CLASSIFIER["Page Classifier"]
        TEXT_EXT["Text Extractor — PyMuPDF"]
        TABLE_EXT["Table Extractor — pdfplumber"]
        OCR["OCR — Tesseract"]
        VISION["Vision LLM — charts & images"]
    end

    subgraph EXTRACTION ["Structured Extraction"]
        SCHEMA["Pydantic Schemas"]
        VALIDATOR["Validation Engine"]
        LLM_EXT["LLM Field Extraction"]
    end

    subgraph STORAGE ["Storage"]
        SQLITE[("SQLite")]
        CHROMA[("ChromaDB")]
    end

    subgraph AGENT ["QA Agent"]
        ROUTER["Tool Router"]
        SQL_TOOL["SQL Tool — read-only, guarded"]
        VECTOR_TOOL["Vector Search"]
        CALC_TOOL["Python Calculator"]
    end

    UPLOAD --> EP_UPLOAD --> CLASSIFIER
    CLASSIFIER -->|digital| TEXT_EXT & TABLE_EXT
    CLASSIFIER -->|scanned| OCR
    CLASSIFIER -->|charts| VISION
    TEXT_EXT & OCR --> CHROMA
    TABLE_EXT & VISION --> LLM_EXT --> SCHEMA --> VALIDATOR --> SQLITE
    ASK --> EP_ASK --> ROUTER
    ROUTER --> SQL_TOOL --> SQLITE
    ROUTER --> VECTOR_TOOL --> CHROMA
    ROUTER --> CALC_TOOL
    SQL_TOOL & VECTOR_TOOL & CALC_TOOL --> RESULTS
```

---

## Quick Start

### Prerequisites
- Python 3.11+
- Tesseract OCR ([install guide](https://github.com/tesseract-ocr/tesseract#installing-tesseract))
- An API key for one of: OpenAI, Anthropic, or Google Gemini

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/doclens.git
cd doclens

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # Linux/Mac
.venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -e ".[dev]"

# 4. Configure environment
cp .env.example .env
# Edit .env — set LLM_PROVIDER and the matching API key

# 5. Run tests
pytest tests/ -v

# 6. Start the API
uvicorn doclens.app.main:app --reload

# 7. Start the UI (in a separate terminal)
streamlit run doclens/ui/app.py
```

### Docker (one command)

```bash
cp .env.example .env
# Edit .env with your API key
docker-compose up --build
```

The API runs on `http://localhost:8000`, the UI on `http://localhost:8501`.

---

## Project Structure

```
doclens/
├── app/                  # FastAPI backend (routes, dependencies)
├── ingestion/            # PDF parsing, OCR, vision analysis, chunking
├── extraction/           # Pydantic schemas, LLM extraction, validation
├── db/                   # SQLAlchemy models, session, repository
├── agent/                # QA agent, tools (SQL/vector/calc), guardrails
├── llm/                  # Provider abstraction (OpenAI/Anthropic/Gemini)
├── vectorstore/          # ChromaDB wrapper, sentence-transformer embeddings
├── ui/                   # Streamlit frontend
├── config.py             # Centralised settings via pydantic-settings
eval/                     # Evaluation dataset + runner
tests/                    # pytest test suite (72 tests)
data/                     # Sample documents
```

---

## Example Questions & Answers

| Question | Tool Used | Answer |
|---|---|---|
| What is the total amount on the Acme Corp invoice? | SQL | The total amount is **\$38.50** |
| What was the revenue in FY2024? | SQL | Revenue was **\$1,200M** |
| Summarize the key findings from the annual report | Vector Search | Revenue grew 15% YoY to \$1.2B; operating margin improved from 18% to 21% |
| What is the tax rate on the invoice? | SQL + Calc | Tax rate = 3.50 / 35.00 = **10%** |
| What is the company's policy on climate change? | Vector Search | "I could not find this in the documents." |

Every answer includes citations: file name, page number, and the SQL query or text chunk used.

---

## Evaluation

The evaluation suite (`eval/dataset.json`) contains **25 questions** with ground-truth answers covering:
- Exact-match lookups (vendor names, dates)
- Numeric extraction (totals, quantities, percentages)
- Narrative comprehension (summaries, qualitative data)
- Out-of-scope questions (should respond "I could not find this")

### Running the evaluation

```bash
python -m eval.run_eval --config default
```

### Metrics measured
| Metric | Description |
|---|---|
| **Answer accuracy** | Does the answer contain the expected value? (fuzzy matching) |
| **Citation correctness** | Does at least one citation reference the right source file/page? |
| **Average latency** | End-to-end time per question |

> **Note:** Actual evaluation results depend on your LLM provider and the documents ingested.
> We report real measurements — no invented metrics.

---

## SQL Guardrails (Security)

The SQL tool applies **5 layers of protection** before any query touches the database:

1. **Empty check** — rejects blank queries
2. **Semicolon block** — prevents multi-statement injection
3. **Keyword blocklist** — blocks INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, TRUNCATE, PRAGMA
4. **AST parsing** (sqlglot) — rejects anything that isn't exactly one SELECT statement
5. **Row limit** — wraps every query in `LIMIT N` (default 100)
6. **Timeout** — kills queries exceeding 5 seconds
7. **Retry with feedback** — on failure, feeds the error back to the agent (max 3 retries)

All 20 guardrail tests pass. See [`tests/test_sql_guardrails.py`](tests/test_sql_guardrails.py).

---

## Design Decisions

| Decision | Choice | Trade-off |
|---|---|---|
| **Agent framework** | Custom plan → execute → synthesise loop | More explicit than ReAct; easier to debug and explain; less flexible than free-form agent |
| **LLM abstraction** | `BaseLLM` interface + Factory pattern | Adds a layer of indirection but lets us swap providers with one env var change |
| **Vector store** | ChromaDB (local, persistent) | Free and zero-config; not suitable for millions of documents (would need Pinecone/Weaviate) |
| **Embeddings** | sentence-transformers (all-MiniLM-L6-v2) | Runs locally for free; smaller model = faster but less accurate than ada-002 |
| **Database** | SQLite via SQLAlchemy | Zero-setup for portfolio/demo; SQLAlchemy lets us switch to PostgreSQL by changing DATABASE_URL |
| **SQL guardrails** | sqlglot AST parsing + blocklist | Belt-and-suspenders: regex alone is fragile, AST alone misses edge cases |
| **Validation** | Deterministic Pydantic + business rules | LLMs hallucinate numbers; we cross-check every value we can and flag mismatches |
| **OCR strategy** | Tesseract primary, vision LLM fallback | Tesseract is free; vision LLM is expensive but more accurate on complex layouts |

---

## Limitations

- **LLM-dependent quality**: Extraction accuracy and answer quality depend heavily on the LLM used. Cheaper models produce more errors.
- **Table extraction**: pdfplumber works well for bordered tables but may miss borderless tables or merged cells.
- **Scale**: ChromaDB and SQLite are suitable for hundreds of documents, not millions. For production scale, switch to PostgreSQL + a managed vector DB.
- **Scanned PDFs**: Tesseract OCR accuracy drops on low-quality scans, unusual fonts, or non-English text.
- **Synchronous processing**: Document upload is currently synchronous. For large files, consider adding a background task queue (Celery/RQ).
- **No authentication**: The API has no auth layer — this is a demo/portfolio project.
- **Evaluation requires LLM**: The evaluation script requires a configured LLM and ingested documents to run.

---

## Tests

```bash
# Run all 72 tests
pytest tests/ -v

# Run specific test files
pytest tests/test_sql_guardrails.py -v    # 27 tests — guardrails + calc safety
pytest tests/test_validation.py -v         # 10 tests — business rule validation
pytest tests/test_schemas.py -v            # 11 tests — Pydantic schema validation
pytest tests/test_database.py -v           #  9 tests — ORM + repository layer
pytest tests/test_ingestion.py -v          # 15 tests — PDF parsing + pipeline
```

---

## Resume Bullet Points

1. **Built DocLens**, a multimodal RAG system that ingests PDFs (digital + scanned), extracts structured data into SQLite, and answers natural-language questions with cited sources using a LangGraph-based agent with SQL, vector-search, and calculation tools.

2. **Designed a 5-layer SQL guardrail system** (keyword blocklist, AST parsing via sqlglot, single-statement enforcement, row limiting, and execution timeouts) with 20+ unit tests to prevent LLM-generated query injection.

3. **Implemented a provider-agnostic LLM abstraction** (Strategy + Factory pattern) supporting OpenAI, Anthropic, and Google Gemini, switchable via a single environment variable with zero business-logic changes.

4. **Built a Pydantic-based extraction and validation pipeline** that cross-checks LLM-extracted invoice data (line-item sums, subtotal + tax = total) and flags mismatches rather than silently accepting them.

5. **Created a 25-question evaluation framework** measuring answer accuracy, citation correctness, and latency, with configurable text-only vs. multimodal comparison to honestly report extraction quality differences.

---

## Interview Preparation (10 Questions)

### 1. How does the system handle both digital and scanned PDFs?
The page classifier checks how much text PyMuPDF can extract. If it's above a threshold, the page is "digital" and we use PyMuPDF for text + pdfplumber for tables. Otherwise, we render the page to an image at 300 DPI and run Tesseract OCR. If Tesseract confidence is below 60%, we fall back to a vision LLM.

### 2. Why did you use SQLAlchemy instead of raw SQL?
SQLAlchemy's ORM gives us database-agnostic code. We develop with SQLite (zero config) and can switch to PostgreSQL by changing one connection string. It also gives us relationship mapping, type safety, and prevents SQL injection in our own code.

### 3. How do the SQL guardrails prevent injection?
Five layers: (1) block semicolons to prevent multi-statement attacks, (2) blocklist DML/DDL keywords, (3) parse with sqlglot to verify it's exactly one SELECT, (4) cap LIMIT to prevent data exfiltration, (5) timeout to prevent resource exhaustion. This is defense-in-depth — any single layer could be bypassed, but all five together are very robust.

### 4. How does the LLM provider abstraction work?
It's a Strategy + Factory pattern. `BaseLLM` is an abstract class with three methods: `complete()`, `complete_with_schema()`, `vision()`. Each provider (OpenAI, Anthropic, Gemini) implements these. The factory reads `LLM_PROVIDER` from the environment and returns the matching implementation. Business logic imports only `BaseLLM`.

### 5. How do you validate LLM extraction output?
After the LLM extracts fields into a Pydantic model, we run deterministic business rules: (a) each line item's qty × price should equal its amount, (b) line items should sum to the subtotal, (c) subtotal + tax should equal the total. Mismatches create `ValidationFlag` records stored in the database — we never silently accept bad data.

### 6. How does the QA agent decide which tool to use?
The agent uses a plan-execute-synthesise flow. The LLM receives the question plus a description of all three tools and the database schema, and returns a JSON plan: `{"tool": "sql|vector|calc|none", "input": "...", "reasoning": "..."}`. Then we execute the chosen tool and pass its results to a synthesis step.

### 7. Why ChromaDB over FAISS?
ChromaDB persists to disk automatically, has a simple Python API, and handles metadata filtering. FAISS is faster for pure similarity search but requires manual serialisation and doesn't store metadata natively. For a portfolio project with hundreds of documents, ChromaDB's simplicity wins.

### 8. How would you scale this system?
(a) Replace SQLite with PostgreSQL, (b) replace ChromaDB with a managed vector DB like Pinecone or Weaviate, (c) add a task queue (Celery + Redis) for async document processing, (d) use a PySpark batch job for bulk ingestion, (e) add caching for repeated queries, (f) deploy behind a load balancer with multiple API replicas.

### 9. What are the main failure modes?
(a) LLM hallucinating numbers — mitigated by validation rules, (b) pdfplumber missing complex tables — mitigated by vision LLM fallback, (c) Tesseract failing on unusual fonts — mitigated by vision LLM fallback, (d) SQL guardrail false positives blocking valid queries — mitigated by retry with error feedback.

### 10. How does the evaluation framework work?
We have 25 questions with ground-truth answers in a JSON file. The runner executes each question through the full agent pipeline and checks: (a) does the answer contain the expected value (fuzzy/numeric/exact match), (b) do the citations reference the correct source file and page, (c) how long did it take. We report accuracy, citation rate, and average latency — no invented metrics.

---

## License

MIT
