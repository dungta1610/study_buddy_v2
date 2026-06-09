"""
rag/hybrid_retriever.py
Combines BM25 and FAISS into a hybrid retriever — không dùng EnsembleRetriever
để tránh lỗi import do thay đổi giữa các version LangChain.

Advanced RAG Concept: Hybrid Retrieval
- BM25 (keyword): tìm theo từ khóa chính xác, tốt với thuật ngữ kỹ thuật
- FAISS (semantic): tìm theo nghĩa, tốt với câu hỏi diễn đạt khác nhau
- Kết hợp: lấy kết quả từ cả 2, dedup, trả về top-k
"""

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document

from rag.loader import load_and_split


def get_retriever(filepath: str):
    """
    Trả về một retriever kết hợp BM25 + FAISS.
    Thay vì dùng EnsembleRetriever (hay bị lỗi import),
    trả về object có method .invoke() tự implement.
    """
    chunks = load_and_split(filepath)

    # Keyword retriever — BM25, không cần embedding
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = 5

    # Semantic retriever — Google embedding
    vectorstore = FAISS.from_documents(
        chunks,
        GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    )
    faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    # Wrapper tự implement hybrid logic — không phụ thuộc EnsembleRetriever
    return HybridRetriever(bm25, faiss_retriever)


class HybridRetriever:
    """
    Kết hợp BM25 + FAISS bằng cách:
    1. Lấy top-5 từ mỗi retriever
    2. Dedup theo page_content
    3. Ưu tiên doc xuất hiện ở cả 2 (score cao hơn)
    4. Trả về top-k
    """

    def __init__(self, bm25, faiss, k: int = 5):
        self.bm25 = bm25
        self.faiss = faiss
        self.k = k

    def invoke(self, query: str) -> list[Document]:
        bm25_docs = self.bm25.invoke(query)
        faiss_docs = self.faiss.invoke(query)

        # Dùng dict để dedup và đếm số lần xuất hiện
        seen: dict[str, tuple[Document, int]] = {}

        for doc in bm25_docs:
            key = doc.page_content.strip()
            if key not in seen:
                seen[key] = (doc, 1)
            else:
                seen[key] = (doc, seen[key][1] + 1)

        for doc in faiss_docs:
            key = doc.page_content.strip()
            if key not in seen:
                seen[key] = (doc, 1)
            else:
                seen[key] = (doc, seen[key][1] + 1)

        # Sắp xếp: doc xuất hiện ở cả 2 retriever lên đầu
        sorted_docs = sorted(seen.values(), key=lambda x: x[1], reverse=True)

        return [doc for doc, _ in sorted_docs[:self.k]]