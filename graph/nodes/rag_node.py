"""
graph/nodes/rag_node.py
Loads a document and stores retrieved context in state.

LangGraph Concept: Persistent Context via State
doc_context is written to state and stays there across all future turns because
LangGraph checkpoints state after each step. Once a document is loaded, every
subsequent call to explain_node or quiz_node automatically has access to it —
the user doesn't need to re-load the file each turn.

Advanced RAG: This node combines two-stage retrieval:
1. Hybrid retrieval (BM25 + FAISS) casts a wide net and returns top-5 candidates
2. Cross-encoder reranking re-scores those candidates with full query-document
   attention, keeping only the top-3 most relevant chunks for the context window.
"""

from langchain_core.messages import AIMessage

from graph.state import StudyState
from rag.hybrid_retriever import get_retriever
from rag.reranker import rerank


def rag_node(state: StudyState) -> dict:
    print("[rag]", flush=True)

    messages = state.get("messages", [])
    last_content = messages[-1].content.strip() if messages else ""

    # Parse filepath from "/load <path>"
    parts = last_content.split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        return {
            "messages": [AIMessage(content="Vui lòng cung cấp đường dẫn file. Ví dụ: /load docs/sample.txt")],
        }

    filepath = parts[1].strip()
    topic = state.get("topic", "") or "Python"

    try:
        retriever = get_retriever(filepath)
        docs = retriever.invoke(topic)
        reranked = rerank(topic, docs, top_n=3)

        context_parts = [f"[Chunk {i}]\n{doc.page_content}" for i, doc in enumerate(reranked, 1)]
        doc_context = "\n\n".join(context_parts)

        return {
            "doc_context": doc_context,
            "messages": [AIMessage(
                content=f"Đã load '{filepath}' thành công. "
                        f"Tìm thấy {len(reranked)} chunks liên quan đến '{topic}'.\n\n"
                        "Bây giờ bạn có thể hỏi về nội dung tài liệu này."
            )],
        }
    except FileNotFoundError:
        return {"messages": [AIMessage(content=f"Không tìm thấy file: '{filepath}'")]}
    except Exception as e:
        return {"messages": [AIMessage(content=f"Lỗi khi load file: {e}")]}
