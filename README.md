# CloudRAG-Ops

[![CloudRAG-Ops CI](https://github.com/sreenithadamayapally83/cloudrag-ops/actions/workflows/ci.yml/badge.svg)](https://github.com/sreenithadamayapally83/cloudrag-ops/actions/workflows/ci.yml)
**Serverless Enterprise RAG & Document Intelligence Platform on Google Cloud**

CloudRAG-Ops is a containerized FastAPI service that ingests enterprise documents (PDF, Markdown, TXT), generates semantic embeddings with **Gemini**, stores chunked vectors and role-based metadata in **Cloud Firestore (NoSQL)**, serves strictly grounded answers with inline page citations, and logs query telemetry (`latency_ms`, `tokens_used`, `top_score`, `grounded`) to **BigQuery**.

---

## Architecture

```mermaid
flowchart LR
    U[User / Client] -->|POST /ingest| API[FastAPI on Cloud Run]
    API -->|Raw File| GCS[Cloud Storage]
    API -->|Chunk + Embed| GEM[Gemini API]
    API -->|Chunks + Vectors + RBAC| FS[(Cloud Firestore NoSQL)]

    U -->|POST /query| API
    API -->|Embed Question| GEM
    API -->|Role-Filtered Top-k| FS
    API -->|Grounded Prompt + Citations| GEM
    API -->|Latency & Tokens| BQ[(BigQuery Telemetry)]
```

---

## Key Features
- **Document Ingestion (`/ingest`):** Extracts page-level text from PDF, Markdown, and TXT files, chunks with configurable overlap, embeds via `gemini-embedding-001`, and persists chunks with `access_role` metadata in Cloud Firestore (and raw files in Cloud Storage).
- **Grounded RAG Querying (`/query`):** Runs cosine similarity top-k retrieval filtered by `access_role` / `doc_id`, enforces strict context-only prompting with `gemini-3.5-flash-lite` to prevent hallucinations, and returns inline `[ref]` citations.
- **Observability & Telemetry:** Logs query latency (`total_latency_ms`, `llm_latency_ms`), `tokens_used`, `top_score`, and `grounded` flag to BigQuery (with automatic local JSONL fallback when `USE_GCP=false`).
- **Production Discipline:** Containerized with `Dockerfile` for **Google Cloud Run**, unit-tested with `pytest`, and automated via **GitHub Actions CI**.

---

## Tech Stack
- **Backend:** Python 3.10, FastAPI, Uvicorn, Pydantic
- **GenAI:** Google GenAI SDK (`google-genai`), `gemini-embedding-001`, `gemini-3.5-flash-lite`
- **Google Cloud:** Cloud Run, Cloud Storage, Cloud Firestore (NoSQL), BigQuery
- **Testing & CI/CD:** pytest, Docker, GitHub Actions

---

## Local Setup

```cmd
git clone [https://github.com/sreenithadamayapally83/cloudrag-ops.git](https://github.com/sreenithadamayapally83/cloudrag-ops.git)
cd cloudrag-ops
py -3.10 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_api_key_here
GENERATION_MODEL=gemini-3.5-flash-lite
USE_GCP=false
```

Run the server and unit tests:
```cmd
uvicorn app.main:app --reload
python -m pytest -v
```

Open Swagger UI at `http://127.0.0.1:8000/docs`.

---

## Deploying to Google Cloud Run (Optional)

```cmd
gcloud run deploy cloudrag-ops --source . --region asia-south1 --allow-unauthenticated
```
Set `USE_GCP=true`, `GCP_PROJECT_ID`, `GCS_BUCKET_NAME`, `FIRESTORE_COLLECTION`, `BIGQUERY_TABLE`, and `GEMINI_API_KEY` as Cloud Run environment variables.