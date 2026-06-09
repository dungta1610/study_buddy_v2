"""
rag/loader.py
Document loading and chunking for RAG ingestion.

RAG Concept: Chunking Strategy
RecursiveCharacterTextSplitter splits at paragraph → sentence → word boundaries in
order (\\n\\n, \\n, " ", "") so chunks stay semantically coherent rather than cutting
mid-sentence. chunk_overlap=60 ensures context is not lost at chunk edges — a sentence
cut at the end of chunk N also appears at the start of chunk N+1, preventing retrieval
misses caused by splitting a key phrase across two chunks.
"""

from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_split(filepath: str) -> list[Document]:
    if filepath.endswith(".md"):
        try:
            from langchain_community.document_loaders import UnstructuredMarkdownLoader
            loader = UnstructuredMarkdownLoader(filepath)
        except ImportError:
            # Fall back to plain text loader if unstructured is not installed
            loader = TextLoader(filepath, encoding="utf-8")
    else:
        loader = TextLoader(filepath, encoding="utf-8")

    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=60,
    )
    return splitter.split_documents(docs)
