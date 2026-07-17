# src/vector_store.py
"""
Backend-agnostic vector store access.

Supports three interchangeable backends, selected via VECTOR_BACKEND in
src/config.py (or the VECTOR_BACKEND env var):

  - "faiss"    local, file-based, zero API keys — the default so the whole
               project runs out of the box for grading/demo purposes.
  - "chroma"   local, persistent, process-safe — a step up from FAISS when
               you want the store to survive being queried from multiple
               places without re-loading a single flat file.
  - "pinecone" managed cloud vector DB — the original backend, kept for
               production-style / scalable deployments.

Every backend exposes the same two operations the rest of the app needs:
create_or_load_vectorstore() and add_documents(vectorstore, docs).
"""

import os
import logging
from typing import List

from langchain.schema import Document
from src import config
from src.helper import download_hugging_face_embeddings

logger = logging.getLogger(__name__)

_embeddings = None


def get_embeddings():
    """Embeddings are expensive to load — build once, reuse everywhere."""
    global _embeddings
    if _embeddings is None:
        _embeddings = download_hugging_face_embeddings()
    return _embeddings


# ---------------------------------------------------------------------------
# FAISS backend
# ---------------------------------------------------------------------------
def _faiss_create_or_load():
    from langchain_community.vectorstores import FAISS

    embeddings = get_embeddings()
    index_file = os.path.join(config.FAISS_DIR, "index.faiss")

    if os.path.exists(index_file):
        logger.info("Loading existing FAISS index from %s", config.FAISS_DIR)
        return FAISS.load_local(
            config.FAISS_DIR, embeddings, allow_dangerous_deserialization=True
        )

    logger.info("No FAISS index found yet at %s — starting empty.", config.FAISS_DIR)
    # FAISS needs at least one document to initialize; seed with a placeholder
    # that carries no real information, then immediately drop the ID once
    # real documents come in via add_documents().
    placeholder = Document(page_content="placeholder", metadata={"source": "__init__"})
    store = FAISS.from_documents([placeholder], embeddings)
    return store


def _faiss_drop_placeholder(store):
    """Remove the one-time seed document used to bootstrap an empty FAISS
    index, once real content has arrived. Safe to call repeatedly."""
    placeholder_ids = [
        doc_id
        for doc_id, doc in store.docstore._dict.items()
        if doc.metadata.get("source") == "__init__"
    ]
    if placeholder_ids:
        store.delete(placeholder_ids)


def _faiss_add_documents(store, docs: List[Document], ids: List[str]):
    store.add_documents(documents=docs, ids=ids)
    _faiss_drop_placeholder(store)
    os.makedirs(config.FAISS_DIR, exist_ok=True)
    store.save_local(config.FAISS_DIR)
    return store


# ---------------------------------------------------------------------------
# ChromaDB backend
# ---------------------------------------------------------------------------
def _chroma_create_or_load():
    from langchain_chroma import Chroma

    embeddings = get_embeddings()
    os.makedirs(config.CHROMA_DIR, exist_ok=True)
    return Chroma(
        collection_name=config.INDEX_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DIR,
    )


def _chroma_add_documents(store, docs: List[Document], ids: List[str]):
    store.add_documents(documents=docs, ids=ids)
    return store


# ---------------------------------------------------------------------------
# Pinecone backend (original, kept for cloud/production use)
# ---------------------------------------------------------------------------
def _pinecone_create_or_load():
    from langchain_pinecone import PineconeVectorStore
    from pinecone import Pinecone, ServerlessSpec

    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "VECTOR_BACKEND=pinecone but PINECONE_API_KEY is not set. "
            "Add it to your .env file, or switch VECTOR_BACKEND to 'faiss' "
            "or 'chroma' to run entirely locally."
        )
    pc = Pinecone(api_key=api_key)

    if not pc.has_index(config.INDEX_NAME):
        pc.create_index(
            name=config.INDEX_NAME,
            dimension=config.EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    embeddings = get_embeddings()
    return PineconeVectorStore(index_name=config.INDEX_NAME, embedding=embeddings)


def _pinecone_add_documents(store, docs: List[Document], ids: List[str]):
    store.add_documents(documents=docs, ids=ids)
    return store


# ---------------------------------------------------------------------------
# Public, backend-agnostic API
# ---------------------------------------------------------------------------
_BACKENDS = {
    "faiss": (_faiss_create_or_load, _faiss_add_documents),
    "chroma": (_chroma_create_or_load, _chroma_add_documents),
    "pinecone": (_pinecone_create_or_load, _pinecone_add_documents),
}


def create_or_load_vectorstore():
    """Creates/loads the configured vector store. This is the single place
    that knows how to connect to whichever backend is active — app.py and
    help.py should both call this instead of duplicating connection logic.
    """
    backend = config.VECTOR_BACKEND
    if backend not in _BACKENDS:
        raise ValueError(
            f"Unknown VECTOR_BACKEND '{backend}'. Choose one of: {list(_BACKENDS)}"
        )
    create_fn, _ = _BACKENDS[backend]
    logger.info("Using vector backend: %s", backend)
    return create_fn()


def add_documents(store, docs: List[Document], ids: List[str]):
    """Upserts documents into whichever backend is active, using the same
    deterministic-ID convention everywhere so re-ingesting a file updates
    existing vectors instead of duplicating them."""
    _, add_fn = _BACKENDS[config.VECTOR_BACKEND]
    return add_fn(store, docs, ids)
