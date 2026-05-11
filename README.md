# Recruitment AI — CV Matching & Ranking API

An AI-powered recruitment backend that parses candidate CVs, embeds them semantically, and ranks applicants against job descriptions using vector similarity search.

---

## Overview

This service exposes a REST API (FastAPI) that handles three core workflows:

1. **Job ingestion** — Accepts raw job data, uses an LLM (Groq/LLaMA) to convert it into a dense semantic paragraph profile, and stores it to disk.
2. **Applicant ingestion** — Accepts a CV (PDF), extracts and structures its content via LLM, generates a vector embedding, and stores it in ChromaDB under the relevant job collection.
3. **Candidate ranking** — Embeds the job profile and queries ChromaDB to return the top-N most semantically similar applicants, filtered by a similarity threshold.

---

## Architecture

```
main.py
├── /jobs/test-job       → Ingest & structure a job description
├── /jobs/add-applicant  → Parse a CV PDF and store applicant embedding
└── /jobs/rank/{job_id}  → Rank applicants for a given job
```

```
src/
├── api/
│   ├── job.py           # POST /jobs/test-job
│   ├── applicants.py    # POST /jobs/add-applicant
│   └── rank.py          # GET  /jobs/rank/{job_id}
├── core/
│   └── groq_manager.py  # Groq LLM client (LLaMA 3.1 8B)
├── embeddings/
│   └── embeddings.py    # Sentence-Transformers (all-MiniLM-L6-v2)
├── pdf_parser/
│   └── pdf_parser.py    # PDF text extraction + LLM structuring pipeline
└── vector_database/
    └── talent_collection.py  # ChromaDB wrapper
data/
├── chroma_db/           # Persistent ChromaDB storage
└── temp_data/           # Structured job profiles (.md files)
models/
└── all-MiniLM-L6-v2/   # Local embedding model
```

---

## Tech Stack

| Component | Technology |
|---|---|
| API Framework | FastAPI + Uvicorn |
| LLM | Groq API (LLaMA 3.1 8B Instant) |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`) |
| Vector DB | ChromaDB (local persistent) |
| PDF Parsing | PyMuPDF (`fitz`) + Tesseract OCR (`pytesseract`) |
| OCR Images | `pdf2image` (Poppler-based) |

---

## Setup

### 1. Prerequisites

- Python 3.9+
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed on your system
- [Poppler](https://poppler.freedesktop.org/) installed (required by `pdf2image`)
- A [Groq API key](https://console.groq.com/)

### 2. Install dependencies

```bash
pip install .
```

### 3. Download the embedding model

Place the `all-MiniLM-L6-v2` model files in `models/all-MiniLM-L6-v2/`, or let Sentence-Transformers download it automatically on first run.

### 4. Configure environment

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 5. Run the server

```bash
python main.py
```

The API will be available at `http://127.0.0.1:8001`.  
Interactive docs: `http://127.0.0.1:8001/docs`

---

## API Reference

### `POST /jobs/test-job`

Structures and saves a job description for later matching.

**Request body:**
```json
{
  "job_id": "job_001",
  "title": "Senior Backend Engineer",
  "description": "We are looking for...",
  "requirements": "5+ years Python experience..."
}
```

**Response:**
```json
{
  "status": "success",
  "processed_job": "job_001",
  "saved_at": "src/data/temp_data/job_001.md"
}
```

---

### `POST /jobs/add-applicant`

Parses a candidate's CV PDF, embeds it, and stores it under a job collection.

**Request body:**
```json
{
  "applicant_id": "applicant_42",
  "job_id": "job_001",
  "cv_path": "path/to/cv.pdf"
}
```

**Constraints:** CV must be ≤ 9 pages.

**Response:**
```json
{
  "status": "success",
  "applicant_id": "applicant_42",
  "job_id": "job_001",
  "cv_id": "cv_john_doe_a1b2c3d4",
  "num_pages": 2,
  "num_chunks": 1
}
```

---

### `GET /jobs/rank/{job_id}?top_n=10&threshold=0.75`

Returns ranked candidates for a job, sorted by semantic similarity.

**Path parameter:** `job_id` — must match a previously ingested job.  
**Query parameters:**
- `top_n` (default: `10`) — maximum number of results
- `threshold` (default: `0.75`) — minimum similarity score (0–1)

**Response:**
```json
{
  "job_id": "job_001",
  "total": 3,
  "candidates": [
    { "applicant_id": "applicant_42", "score": 0.91 },
    ...
  ]
}
```

---

## CV Processing Pipeline

For each uploaded PDF, the processor runs the following steps:

1. **Page extraction** — Each page is read digitally (PyMuPDF) or via OCR (Tesseract) if the page is scanned (detected by low character count).
2. **Chunking** — Pages are grouped into chunks of 3 pages each.
3. **LLM extraction** — Each chunk is sent to Groq/LLaMA to extract a structured Markdown profile (skills, experience, tools, education, etc.).
4. **Merging** — If the CV spans multiple chunks, a second LLM call consolidates and deduplicates all partial profiles into one.
5. **Embedding** — The merged profile is encoded using `all-MiniLM-L6-v2`.
6. **Storage** — The embedding is stored in ChromaDB under the job's collection.

---

## Batch Processing (Offline)

You can process a folder of CVs in bulk without using the API:

```python
from src.pdf_parser.pdf_parser import OfflinePDFProcessor

processor = OfflinePDFProcessor(job_uuid="job_001")
processor.run_cycle(
    input_folder="path/to/cvs/",
    output_folder="path/to/output/"
)
```

This will generate a `.md` profile and a `_debug.json` file per CV, and store all embeddings in ChromaDB automatically.

---

## Notes

- CV IDs are deterministic: the same file always produces the same ID (`cv_{filename}_{md5_hash[:8]}`), making reprocessing idempotent.
- The ChromaDB database persists at `data/chroma_db/` across restarts.
- Each job has its own isolated ChromaDB collection, so applicants across different jobs don't interfere.
- Structured job profiles are stored as `.md` files in `data/temp_data/`.