import datetime
import json
import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID", "").strip()
GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME", "").strip()
FIRESTORE_COLLECTION = os.getenv("FIRESTORE_COLLECTION", "doc_chunks").strip()
BIGQUERY_TABLE = os.getenv("BIGQUERY_TABLE", "").strip()  # e.g. project.dataset.table
USE_GCP = os.getenv("USE_GCP", "false").lower() == "true"

# Lazy-initialized GCP clients (only created when USE_GCP=true)
_storage_client = None
_firestore_client = None
_bigquery_client = None

# Local fallback store so everything runs & tests cleanly without live GCP billing
_LOCAL_CHUNKS: List[Dict[str, Any]] = []
LOCAL_TELEMETRY_FILE = "local_telemetry.jsonl"


def _get_storage_client():
    global _storage_client
    if _storage_client is None:
        from google.cloud import storage

        _storage_client = storage.Client(project=GCP_PROJECT_ID or None)
    return _storage_client


def _get_firestore_client():
    global _firestore_client
    if _firestore_client is None:
        from google.cloud import firestore

        _firestore_client = firestore.Client(project=GCP_PROJECT_ID or None)
    return _firestore_client


def _get_bigquery_client():
    global _bigquery_client
    if _bigquery_client is None:
        from google.cloud import bigquery

        _bigquery_client = bigquery.Client(project=GCP_PROJECT_ID or None)
    return _bigquery_client


def upload_raw_document(doc_id: str, filename: str, file_bytes: bytes) -> str:
    """Upload raw PDF/MD document to Google Cloud Storage (or simulate locally)."""
    blob_path = f"uploads/{doc_id}/{filename}"
    if USE_GCP and GCS_BUCKET_NAME:
        bucket = _get_storage_client().bucket(GCS_BUCKET_NAME)
        blob = bucket.blob(blob_path)
        blob.upload_from_string(file_bytes)
        return f"gs://{GCS_BUCKET_NAME}/{blob_path}"
    return f"local://{blob_path}"


def save_chunks_to_firestore(chunks: List[Dict[str, Any]]) -> int:
    """Persist chunk documents + embeddings + metadata into Cloud Firestore (NoSQL)."""
    if not chunks:
        return 0

    if USE_GCP:
        db = _get_firestore_client()
        batch = db.batch()
        col_ref = db.collection(FIRESTORE_COLLECTION)
        for chunk in chunks:
            doc_ref = col_ref.document(f"{chunk['doc_id']}_{chunk['chunk_index']}")
            batch.set(doc_ref, chunk)
        batch.commit()
        return len(chunks)

    _LOCAL_CHUNKS.extend(chunks)
    return len(chunks)


def fetch_chunks_for_query(
    access_role: Optional[str] = None,
    doc_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Fetch candidate chunks from Firestore (filtered by metadata)."""
    if USE_GCP:
        db = _get_firestore_client()
        query = db.collection(FIRESTORE_COLLECTION)
        if access_role:
            query = query.where("access_role", "==", access_role)
        if doc_id:
            query = query.where("doc_id", "==", doc_id)
        return [doc.to_dict() for doc in query.stream()]

    results = _LOCAL_CHUNKS
    if access_role:
        results = [c for c in results if c.get("access_role") == access_role]
    if doc_id:
        results = [c for c in results if c.get("doc_id") == doc_id]
    return results


def log_query_telemetry(record: Dict[str, Any]) -> None:
    """Stream query latency, token count, and grounding status to BigQuery."""
    payload = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        **record,
    }

    if USE_GCP and BIGQUERY_TABLE:
        client = _get_bigquery_client()
        errors = client.insert_rows_json(BIGQUERY_TABLE, [payload])
        if errors:
            raise RuntimeError(f"BigQuery insert error: {errors}")
        return

    with open(LOCAL_TELEMETRY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")