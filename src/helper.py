import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from src import config


# Extract Data From the PDF File
def load_pdf_file(data_dir: str) -> List[Document]:
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"PDF data directory not found: {data_dir}")

    loader = DirectoryLoader(data_dir, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()

    if not documents:
        raise ValueError(f"No PDF files found in {data_dir}")

    return documents


# Filter only useful metadata
def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    """
    Given a list of Document objects, return a new list of Document objects
    containing only 'source' in metadata and the original page_content.
    """
    minimal_docs: List[Document] = []
    for doc in docs:
        src = doc.metadata.get("source")
        minimal_docs.append(
            Document(page_content=doc.page_content, metadata={"source": src})
        )
    return minimal_docs


# Split the Data into Text Chunks
def text_split(extracted_data: List[Document]) -> List[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    return text_splitter.split_documents(extracted_data)


# Download the Embeddings from HuggingFace
def download_hugging_face_embeddings() -> HuggingFaceEmbeddings:
    # 384 dimensions — must match EMBEDDING_DIM in src/config.py
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
