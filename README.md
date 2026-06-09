# Study Buddy v2 — Adaptive Learning Agent

Nâng cấp từ CLI chatbot đơn giản thành một **Adaptive Learning Agent** dùng LangGraph. Project được thiết kế để học LangGraph + Advanced RAG.

## 1. Cài đặt

```bash
cd study_buddy_v2
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Điền OPENAI_API_KEY vào .env
```

## 2. Cách chạy

```bash
# Từ thư mục study_buddy_v2/
python main.py
```

## 3. Lệnh đặc biệt

| Lệnh | Mô tả |
|------|-------|
| `/load <path>` | Load tài liệu vào RAG context. Ví dụ: `/load docs/sample.txt` |
| `/style simple` | Đổi sang giải thích ngôn ngữ đơn giản |
| `/style analogy` | Đổi sang giải thích bằng phép so sánh thực tế |
| `/style technical` | Đổi sang giải thích chuyên sâu kỹ thuật |
| `/score` | Xem điểm tích lũy hiện tại |
| `/help` | Hiện danh sách lệnh |
| `/quit` | Thoát |

**Ví dụ phiên học:**
```
You: explain Python GIL
[supervisor]
[explain]
GIL (Global Interpreter Lock) là...

You: quiz me
[supervisor]
[quiz]
**Quiz (easy)** — Câu hỏi True/False...

You: True
[supervisor]
[evaluator]
✓ correct — Đúng rồi! GIL đảm bảo...
Score: 10/100
```

## 4. Giải thích LangGraph Flow

```
         START
           │
           ▼
      [supervisor]  ← phân loại intent từ tin nhắn user
           │
    ┌──────┼──────┬──────┬──────┐
    ▼      ▼      ▼      ▼      ▼
[explain][quiz][eval][rag][explain]  (summary → reuse explain)
    │      │      │      │
    └──────┴──────┴──────┘
           │
          END
```

**StateGraph** wires nodes quanh một `StudyState` TypedDict được chia sẻ:

- **supervisor_node**: Đọc `messages[-1]`, gọi LLM để classify intent, trả về `{"route": "explain"|"quiz"|"evaluate"|"rag"|"summary"}`. `add_conditional_edges()` đọc field `route` này để dispatch đến node phù hợp.

- **explain_node**: Đọc `topic`, `style`, `doc_context` từ state; gọi LCEL chain; trả về `{"messages": [AIMessage(...)]}`. Messages được *append* qua `add_messages` reducer — không bao giờ replace list cũ.

- **quiz_node**: Đọc `score` để chọn độ khó (< 30 → easy, 30–70 → medium, ≥ 70 → hard); lưu đáp án vào `pending_answer` để evaluator dùng lượt sau.

- **evaluator_node**: Đọc `messages[-1]` (câu trả lời user) và `pending_answer` (lưu từ lượt trước); gọi LLM chấm điểm; cộng điểm vào `score`; xóa `pending_answer`.

- **rag_node**: Parse `filepath` từ `/load` command; gọi `hybrid_retriever` + `reranker`; lưu `doc_context` vào state — context này tồn tại qua các lượt nhờ checkpointing.

**Checkpointing**: `SqliteSaver` (hoặc `MemorySaver` fallback) lưu state sau mỗi bước. Cùng `thread_id` luôn resume đúng session — score và doc_context không bị mất giữa các turn.

## 5. Giải thích Advanced RAG

### Hybrid Retrieval (BM25 + FAISS)

```
User query
    │
    ├──► BM25Retriever  ──► top-5 (keyword match)     ─┐
    │                                                   ├──► EnsembleRetriever (RRF)
    └──► FAISS Retriever ──► top-5 (semantic match)   ─┘
                                    │
                               top-10 candidates
                                    │
                                    ▼
                          CrossEncoder reranker
                                    │
                               top-3 chunks  ──► doc_context in state
```

**Tại sao kết hợp BM25 + FAISS?**

| | BM25 (Sparse) | FAISS (Dense) |
|---|---|---|
| Tốt khi | Exact keyword, proper nouns, technical terms | Paraphrase, synonyms, conceptual similarity |
| Yếu khi | Query dùng từ đồng nghĩa | Rare terms không có trong training data |
| Chi phí | Không cần embedding | Cần gọi OpenAI Embeddings API |

`EnsembleRetriever` dùng **Reciprocal Rank Fusion (RRF)**: document nào được cả hai retriever rank cao sẽ có score tổng hợp mạnh nhất. Weights `[0.4, 0.6]` cho semantic search nhỉnh hơn một chút vì nó generalize tốt hơn.

### Two-Stage Retrieval: Bi-encoder vs Cross-encoder

**Stage 1 — Bi-encoder (FAISS)**: Query và document được encode *độc lập* thành dense vectors, so sánh bằng cosine similarity. **Nhanh** vì document embeddings pre-computed. Nhưng **kém chính xác** vì query và document không "nhìn thấy nhau" khi encode.

**Stage 2 — Cross-encoder (`ms-marco-MiniLM-L-6-v2`)**: Query và document được *nối lại* thành một chuỗi duy nhất, cho qua transformer cùng lúc. Model attend cả hai đồng thời → **chính xác hơn nhiều**. Nhưng **chậm** (O(n) inference per candidate) nên chỉ dùng cho shortlist top-5–10 từ stage 1.
