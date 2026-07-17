"""
One-time (or re-runnable) bulk ingestion script: loads every PDF in data/,
chunks it, and upserts it into the configured vector store (FAISS by
default — see src/config.py to switch to Chroma or Pinecone).

Run with:
    python help.py
"""

from dotenv import load_dotenv

from src import ingest

load_dotenv()


def main():
    print("Loading and ingesting PDFs from data/ ...")
    result = ingest.ingest_directory()
    print(result["message"])


if __name__ == "__main__":
    main()
