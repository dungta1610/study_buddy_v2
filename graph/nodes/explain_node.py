"""
graph/nodes/explain_node.py
Generates a style-aware explanation of the current topic.

LangGraph Concept: State Reads & Message Reducer
This node reads three state fields (topic, style, doc_context) and writes back
{"messages": [AIMessage(...)]}. Because messages uses the add_messages reducer,
the AIMessage is appended to history rather than replacing it — the conversation
accumulates naturally without any manual list management.
"""

from langchain_core.messages import AIMessage

# [SỬA] Thay langchain_openai bằng langchain_google_genai
from langchain_google_genai import ChatGoogleGenerativeAI

from graph.state import StudyState
from chains.explain_chain import get_explain_chain
from prompts.templates import EXPLAIN_PROMPT_MAP

# [SỬA] Dùng Gemini
_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
_chain = get_explain_chain(_llm)


def explain_node(state: StudyState) -> dict:
    print("[explain]", flush=True)

    topic = state.get("topic", "") or "the topic you asked about"
    style = state.get("style", "simple")
    doc_context = state.get("doc_context", "") or "(no document loaded — answering from training knowledge)"
    messages = state.get("messages", [])

    history = messages[:-1] if len(messages) > 1 else []

    response = _chain.invoke({
        "topic": topic,
        "style": style,
        "style_instruction": EXPLAIN_PROMPT_MAP.get(style, EXPLAIN_PROMPT_MAP["simple"]),
        "doc_context": doc_context,
        "history": history,
    })

    return {"messages": [AIMessage(content=response)]}