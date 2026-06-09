"""
chains/explain_chain.py
LCEL chain factory for topic explanations with style awareness.

LangGraph Concept: LCEL (LangChain Expression Language)
Chains compose prompt, model, and parser using the pipe operator (|).
get_explain_chain is a factory that returns a Runnable — it can be invoked,
streamed, or batched without changing its interface.
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable

# [SỬA] Thay langchain_openai bằng langchain_google_genai
from langchain_google_genai import ChatGoogleGenerativeAI


# [SỬA] Type hint dùng ChatGoogleGenerativeAI
def get_explain_chain(llm: ChatGoogleGenerativeAI) -> Runnable:
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Bạn là Study Buddy — một gia sư học thuật thân thiện và kiên nhẫn.\n"
            "Chủ đề đang học: {topic}\n\n"
            "Phong cách giải thích: {style}\n"
            "Hướng dẫn phong cách: {style_instruction}\n\n"
            "Tài liệu tham khảo (nếu có):\n{doc_context}\n\n"
            "Hãy trả lời dựa trên tài liệu tham khảo nếu có liên quan.",
        ),
        MessagesPlaceholder(variable_name="history"),
        ("human", "Giải thích chủ đề '{topic}' theo phong cách đã chọn."),
    ])
    return prompt | llm | StrOutputParser()