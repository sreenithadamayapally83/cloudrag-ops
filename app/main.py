import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.gcp_services import (
    USE_GCP,
    fetch_chunks_for_query,
    log_query_telemetry,
    save_chunks_to_firestore,
    upload_raw_document,
)
from app.rag_engine import (
    chunk_text,
    extract_pages,
    generate_grounded_answer,
    get_embedding,
    retrieve_top_k,
)

app = FastAPI(
    title="CloudRAG-Ops",
    description="Serverless Enterprise RAG & Document Intelligence API on Google Cloud",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="User question to answer")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of chunks to retrieve")
    access_role: Optional[str] = Field(
        default=None, description="Optional RBAC filter (e.g. 'analyst', 'admin')"
    )
    doc_id: Optional[str] = Field(default=None, description="Optional document ID filter")


class Citation(BaseModel):
    ref: int
    source: str
    page: int
    score: float


class QueryResponse(BaseModel):
    answer: str
    grounded: bool
    citations: List[Citation]
    total_latency_ms: float
    llm_latency_ms: float
    tokens_used: int
    mode: str


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "cloudrag-ops",
        "mode": "gcp" if USE_GCP else "local",
    }


@app.post("/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    access_role: str = Form(default="analyst"),
) -> Dict[str, Any]:
    """Upload a PDF/Markdown document, chunk it, embed via Gemini, and store in Firestore."""
    filename = file.filename or "uploaded_doc.txt"
    if not filename.lower().endswith((".pdf", ".md", ".txt")):
        raise HTTPException(
            status_code=400,
            detail="Only .pdf, .md, and .txt files are supported.",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    doc_id = str(uuid.uuid4())[:8]
    storage_uri = upload_raw_document(doc_id, filename, file_bytes)

    pages = extract_pages(file_bytes, filename)
    raw_chunks = chunk_text(pages)
    if not raw_chunks:
        raise HTTPException(
            status_code=400,
            detail="No readable text could be extracted from the document.",
        )

    records: List[Dict[str, Any]] = []
    for chunk in raw_chunks:
        embedding = get_embedding(chunk["text"])
        records.append(
            {
                "doc_id": doc_id,
                "source": filename,
                "storage_uri": storage_uri,
                "access_role": access_role,
                "chunk_index": chunk["chunk_index"],
                "page": chunk["page"],
                "text": chunk["text"],
                "embedding": embedding,
            }
        )

    saved_count = save_chunks_to_firestore(records)
    return {
        "status": "ingested",
        "doc_id": doc_id,
        "source": filename,
        "storage_uri": storage_uri,
        "access_role": access_role,
        "chunks_stored": saved_count,
    }


@app.post("/query", response_model=QueryResponse)
def query_documents(payload: QueryRequest) -> QueryResponse:
    """Embed question, retrieve top-k chunks from Firestore, and generate cited answer."""
    total_start = time.perf_counter()

    candidates = fetch_chunks_for_query(
        access_role=payload.access_role,
        doc_id=payload.doc_id,
    )
    query_embedding = get_embedding(payload.question)
    top_chunks = retrieve_top_k(query_embedding, candidates, top_k=payload.top_k)

    generation = generate_grounded_answer(payload.question, top_chunks)
    total_latency_ms = round((time.perf_counter() - total_start) * 1000, 2)

    top_score = top_chunks[0]["score"] if top_chunks else 0.0
    log_query_telemetry(
        {
            "question": payload.question,
            "access_role": payload.access_role or "all",
            "doc_id": payload.doc_id or "all",
            "top_k": payload.top_k,
            "top_score": top_score,
            "grounded": generation["grounded"],
            "tokens_used": generation["tokens_used"],
            "llm_latency_ms": generation["llm_latency_ms"],
            "total_latency_ms": total_latency_ms,
        }
    )

    return QueryResponse(
        answer=generation["answer"],
        grounded=generation["grounded"],
        citations=[Citation(**c) for c in generation["citations"]],
        total_latency_ms=total_latency_ms,
        llm_latency_ms=generation["llm_latency_ms"],
        tokens_used=generation["tokens_used"],
        mode="gcp" if USE_GCP else "local",
    )