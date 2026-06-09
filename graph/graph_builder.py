"""
graph/graph_builder.py
Assembles the LangGraph StateGraph for Study Buddy v2.

LangGraph Concept: StateGraph + Conditional Edges + Checkpointing
- StateGraph(StudyState) wires nodes around a shared typed state dict.
- add_conditional_edges reads a field from state ("route") set by supervisor_node
  to dispatch to the right worker node. This is the idiomatic LangGraph pattern
  for routing: declare the branching topology once at graph-build time, then let
  state data drive which path executes at runtime.
- SqliteSaver (falling back to MemorySaver) checkpoints state after every step.
  The thread_id in config acts like a session ID — the same thread always resumes
  from its last checkpointed state, enabling multi-turn conversations.
"""

from langgraph.graph import StateGraph, START, END

from graph.state import StudyState
from graph.nodes.supervisor import supervisor_node
from graph.nodes.explain_node import explain_node
from graph.nodes.quiz_node import quiz_node
from graph.nodes.evaluator_node import evaluator_node
from graph.nodes.rag_node import rag_node


def _make_checkpointer():
    try:
        import sqlite3
        from langgraph.checkpoint.sqlite import SqliteSaver
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        return SqliteSaver(conn)
    except (ImportError, Exception):
        from langgraph.checkpoint.memory import MemorySaver
        return MemorySaver()


def build_graph():
    builder = StateGraph(StudyState)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("explain", explain_node)
    builder.add_node("quiz", quiz_node)
    builder.add_node("evaluator", evaluator_node)
    builder.add_node("rag", rag_node)

    builder.add_edge(START, "supervisor")

    # Conditional dispatch: supervisor sets state["route"], graph reads it here
    builder.add_conditional_edges(
        "supervisor",
        lambda state: state.get("route", "explain"),
        {
            "explain": "explain",
            "quiz": "quiz",
            "evaluate": "evaluator",
            "rag": "rag",
            "summary": "explain",  # reuse explain node for conversation summaries
        },
    )

    builder.add_edge("explain", END)
    builder.add_edge("quiz", END)
    builder.add_edge("evaluator", END)
    builder.add_edge("rag", END)

    checkpointer = _make_checkpointer()
    return builder.compile(checkpointer=checkpointer)


# Shared config — thread_id acts as a session key for checkpointing
config = {"configurable": {"thread_id": "session-1"}}
