# src/ingest.py
"""
Shared document ingestion pipeline: load -> chunk -> embed -> upsert.

Both help.py (one-time/bulk CLI ingestion of a data/ folder) and app.py's
/upload route (live, user-driven document upload) call into this module,
so there is exactly one place that defines how a document becomes vectors.
"""

import hashlib
import logging
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.schema import Document

from src import config
from src.helper import filter_to_minimal_docs, text_split
from src import vector_store

logger = logging.getLogger(__name__)

_LOADERS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
}


def _make_chunk_id(text: str, source: str, index: int) -> str:
    """Deterministic ID per chunk (content + position) so re-ingesting a
    file updates existing vectors instead of creating duplicates."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return f"{source}-{index}-{digest}"


def load_single_file(file_path: str) -> List[Document]:
    ext = "." + file_path.rsplit(".", 1)[-1].lower() if "." in file_path else ""
    loader_cls = _LOADERS.get(ext)
    if loader_cls is None:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {list(_LOADERS)}"
        )
    return loader_cls(file_path).load()


def ingest_files(file_paths: List[str], store=None) -> dict:
    """Ingests one or more files (already saved to disk) into the vector
    store. Returns a small summary dict so callers (e.g. the /upload route)
    can report back to the user what happened.
    """
    store = store or vector_store.create_or_load_vectorstore()

    all_docs: List[Document] = []
    for path in file_paths:
        docs = load_single_file(path)
        all_docs.extend(docs)
        logger.info("Loaded %d page(s)/section(s) from %s", len(docs), path)

    if not all_docs:
        return {"files": file_paths, "chunks_added": 0, "message": "No content extracted."}

    filtered_docs = filter_to_minimal_docs(all_docs)
    chunks = text_split(filtered_docs)

    ids = [
        _make_chunk_id(doc.page_content, doc.metadata.get("source", "unknown"), i)
        for i, doc in enumerate(chunks)
    ]

    vector_store.add_documents(store, chunks, ids)

    return {
        "files": file_paths,
        "chunks_added": len(chunks),
        "message": f"Ingested {len(chunks)} chunks from {len(file_paths)} file(s).",
    }


def ingest_directory(data_dir: str = None, store=None) -> dict:
    """Bulk ingestion of every PDF in a directory — used by help.py."""
    import os

    data_dir = data_dir or config.DATA_DIR
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    file_paths = [
        os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.lower().endswith(".pdf")
    ]
    if not file_paths:
        raise ValueError(f"No PDF files found in {data_dir}")

    return ingest_files(file_paths, store=store)
