import io
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gemini-3.5-flash-lite")

# Initialize client once when API key is present
client: Optional[genai.Client] = None
if GEMINI_API_KEY:
    client = genai.Client(api_key=GEMINI_API_KEY)


def extract_pages(file_bytes: bytes, filename: str) -> List[Tuple[int, str]]:
    """Extract text page-by-page from a PDF or UTF-8 text/Markdown file."""
    lower_name = filename.lower()
    if lower_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        pages: List[Tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        return pages

    # Fallback for .md / .txt files
    text = file_bytes.decode("utf-8", errors="ignore").strip()
    return [(1, text)] if text else []


def chunk_text(
    pages: List[Tuple[int, str]],
    chunk_size: int = 800,
    overlap: int = 150,
) -> List[Dict[str, Any]]:
    """Split extracted pages into overlapping text chunks with page metadata."""
    chunks: List[Dict[str, Any]] = []
    chunk_index = 0

    for page_num, text in pages:
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + chunk_size, text_len)
            snippet = text[start:end].strip()
            if snippet:
                chunks.append(
                    {
                        "chunk_index": chunk_index,
                        "page": page_num,
                        "text": snippet,
                    }
                )
                chunk_index += 1
            if end == text_len:
                break
            start = max(end - overlap, start + 1)

    return chunks


def get_embedding(text: str) -> List[float]:
    """Generate an embedding vector for a single text string using Gemini."""
    if client is None:
        raise RuntimeError("GEMINI_API_KEY is not configured in .env")

    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
    )
    return list(result.embeddings[0].values)


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def retrieve_top_k(
    query_embedding: List[float],
    candidates: List[Dict[str, Any]],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Rank candidate chunks by cosine similarity and return the top-k results."""
    scored: List[Dict[str, Any]] = []
    for item in candidates:
        embedding = item.get("embedding")
        if not embedding:
            continue
        score = cosine_similarity(query_embedding, embedding)
        scored.append({**item, "score": round(score, 4)})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def generate_grounded_answer(
    question: str,
    retrieved_chunks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Generate a strictly grounded answer with page citations and telemetry."""
    if client is None:
        raise RuntimeError("GEMINI_API_KEY is not configured in .env")

    if not retrieved_chunks:
        return {
            "answer": "Not found in the provided documents.",
            "grounded": False,
            "citations": [],
            "tokens_used": 0,
            "llm_latency_ms": 0.0,
        }

    context_blocks: List[str] = []
    citations: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk.get("source", "unknown")
        page = chunk.get("page", 1)
        score = chunk.get("score", 0.0)
        text = chunk.get("text", "")
        context_blocks.append(f"[{idx}] (Source: {source}, Page {page})\n{text}")
        citations.append(
            {
                "ref": idx,
                "source": source,
                "page": page,
                "score": score,
            }
        )

    context_str = "\n\n".join(context_blocks)
    prompt = (
        "You are an enterprise policy & technical assistant.\n"
        "Answer the question strictly using ONLY the context below.\n"
        "If the answer is not explicitly supported by the context, respond with:\n"
        "\"Not found in the provided documents.\"\n"
        "Include inline bracket citations like [1] or [2] for every factual claim.\n\n"
        f"CONTEXT:\n{context_str}\n\n"
        f"QUESTION: {question}\n"
        "ANSWER:"
    )

    start_t = time.perf_counter()
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    llm_latency_ms = round((time.perf_counter() - start_t) * 1000, 2)

    answer_text = (response.text or "").strip()
    grounded = "not found in the provided documents" not in answer_text.lower()

    tokens_used = 0
    if response.usage_metadata and response.usage_metadata.total_token_count:
        tokens_used = int(response.usage_metadata.total_token_count)

    return {
        "answer": answer_text,
        "grounded": grounded,
        "citations": citations,
        "tokens_used": tokens_used,
        "llm_latency_ms": llm_latency_ms,
    }