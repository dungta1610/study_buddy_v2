"""
graph/state.py
Defines StudyState — the shared data structure that flows through all LangGraph nodes.

LangGraph Concept: State & Reducers
Every node reads from and writes to this TypedDict. LangGraph merges the dict
returned by each node into the existing state. Scalar fields are replaced directly.
The special `Annotated[list[BaseMessage], add_messages]` field uses a *reducer*:
instead of replacing the messages list, LangGraph *appends* new messages to it.
This is how conversation history accumulates automatically without manual management.
"""

from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class StudyState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]  # reducer: appends, never replaces
    topic: str          # current study topic, default ""
    score: int          # accumulated score 0-100, default 0
    doc_context: str    # RAG-retrieved context, default ""
    style: str          # explain style: "simple" | "analogy" | "technical", default "simple"
    pending_answer: str # expected answer waiting to be graded, default ""
    route: str          # routing signal set by supervisor, default "explain"
