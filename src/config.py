# src/config.py
"""
Central configuration for the assistant.

Everything that used to be hardcoded (which vector DB, which persona/domain,
where files live) is read from environment variables here, with sensible
local-friendly defaults. This is what makes the app:
  - runnable with zero paid API keys (FAISS backend, local embeddings)
  - swappable between FAISS / ChromaDB / Pinecone without touching code
  - reusable for a different domain (legal, finance, general research) by
    just changing ASSISTANT_PERSONA instead of editing prompts by hand
"""

import os

# --- Vector store backend -------------------------------------------------
# One of: "faiss" (local, default, no API key needed), "chroma" (local,
# persistent), "pinecone" (managed, cloud, needs PINECONE_API_KEY).
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "faiss").strip().lower()

INDEX_NAME = os.getenv("INDEX_NAME", "smart-assistant")
EMBEDDING_DIM = 384  # dimension of sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --- Local storage paths ----------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.getenv("DATA_DIR", os.path.join(BASE_DIR, "data"))
UPLOAD_DIR = os.getenv("UPLOAD_DIR", os.path.join(BASE_DIR, "uploads"))
FAISS_DIR = os.getenv("FAISS_DIR", os.path.join(BASE_DIR, "vectorstore", "faiss_index"))
CHROMA_DIR = os.getenv("CHROMA_DIR", os.path.join(BASE_DIR, "vectorstore", "chroma_db"))

# --- Retrieval ---------------------------------------------------------------
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "3"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "20"))

# --- Persona / domain ---------------------------------------------------------
# Selects which system prompt template (src/prompt.py) the assistant uses.
# "medical" keeps the original chatbot behaviour; "general" turns it into a
# domain-agnostic research assistant, matching the base assignment brief.
ASSISTANT_PERSONA = os.getenv("ASSISTANT_PERSONA", "medical").strip().lower()

# --- Evaluation ----------------------------------------------------------------
# If "true", every answer is scored with RAGAs (faithfulness, answer
# relevancy, context precision) using the same LLM/embeddings already
# configured — no separate OpenAI key required. If RAGAs or its judge call
# fails for any reason, evaluation.py transparently falls back to a fast
# local heuristic so the app never breaks because of the eval layer.
ENABLE_EVALUATION = os.getenv("ENABLE_EVALUATION", "true").strip().lower() == "true"

for _dir in (UPLOAD_DIR, os.path.dirname(FAISS_DIR), CHROMA_DIR):
    os.makedirs(_dir, exist_ok=True)
