"""
graph/nodes/supervisor.py
Routes user intent to the appropriate downstream node.

LangGraph Concept: Conditional Routing via State
The supervisor acts as a dispatcher. It returns {"route": <intent>} to update state,
and graph_builder.py's add_conditional_edges() reads that field to decide which node
runs next. This is the idiomatic LangGraph way to branch logic — declarative routing
at graph-build time rather than imperative if/elif inside a monolithic node.

No tool calling, no AgentExecutor — just a plain LLM call + StrOutputParser + if/elif.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# [SỬA] Thay langchain_openai bằng langchain_google_genai
from langchain_google_genai import ChatGoogleGenerativeAI

from graph.state import StudyState
from prompts.templates import SUPERVISOR_PROMPT

# [SỬA] Dùng Gemini
_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

_prompt = ChatPromptTemplate.from_messages([
    ("system", SUPERVISOR_PROMPT),
    ("human", "{input}"),
])

_chain = _prompt | _llm | StrOutputParser()

_VALID_ROUTES = {"explain", "quiz", "evaluate", "rag", "summary"}


def supervisor_node(state: StudyState) -> dict:
    print("[supervisor]", flush=True)

    messages = state.get("messages", [])
    last_message = messages[-1] if messages else None
    user_input = last_message.content if last_message else ""

    if user_input.strip().lower().startswith("/style"):
        parts = user_input.strip().split()
        style = parts[1].lower() if len(parts) >= 2 else ""
        if style in ("simple", "analogy", "technical"):
            return {"route": "explain", "style": style}
        return {"route": "explain"}

    if user_input.strip().lower().startswith("/load"):
        return {"route": "rag"}

    raw = _chain.invoke({"input": user_input})
    intent = raw.strip().lower().split()[0] if raw.strip() else "explain"

    if intent not in _VALID_ROUTES:
        intent = "explain"

    updates: dict = {"route": intent}

    if intent in ("explain", "quiz") and user_input.strip():
        updates["topic"] = user_input[:150].strip()

    return updates