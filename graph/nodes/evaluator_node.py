"""
graph/nodes/evaluator_node.py
Grades user answers and updates the accumulated score.

LangGraph Concept: Cross-Turn State Access
This node reads pending_answer that was stored by quiz_node on the *previous* turn.
Scalar fields like "score" (int) are replaced directly on each update — no reducer
needed, unlike the messages list which uses add_messages.
"""

from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# [SỬA] Thay langchain_openai bằng langchain_google_genai
from langchain_google_genai import ChatGoogleGenerativeAI

from graph.state import StudyState
from prompts.templates import EVALUATOR_PROMPT

# [SỬA] Dùng Gemini
_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


def evaluator_node(state: StudyState) -> dict:
    print("[evaluator]", flush=True)

    messages = state.get("messages", [])
    user_answer = messages[-1].content if messages else ""
    expected = state.get("pending_answer", "")
    score = state.get("score", 0)

    if not expected:
        return {
            "messages": [AIMessage(content="Chưa có câu hỏi nào đang chờ chấm điểm. Hãy gõ /quiz để bắt đầu.")],
        }

    prompt = ChatPromptTemplate.from_messages([
        ("system", EVALUATOR_PROMPT),
        ("human", "Expected answer: {expected}\nStudent's answer: {user_answer}"),
    ])
    chain = prompt | _llm | StrOutputParser()

    result = chain.invoke({"expected": expected, "user_answer": user_answer})
    result_lower = result.lower()

    if result_lower.startswith("correct"):
        score += 10
        prefix = "✓ "
    elif result_lower.startswith("partial"):
        score += 5
        prefix = "◑ "
    else:
        prefix = "✗ "

    return {
        "messages": [AIMessage(content=prefix + result)],
        "score": score,
        "pending_answer": "",
    }