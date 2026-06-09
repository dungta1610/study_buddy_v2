"""
graph/nodes/quiz_node.py
Generates adaptive quiz questions that scale with the learner's score.

LangGraph Concept: Adaptive Behavior via State
The difficulty of the generated question depends on the "score" field in state.
"pending_answer" is stored in state so evaluator_node can grade it on the
*next* user turn, demonstrating how LangGraph state bridges information across
multiple turns of a conversation.
"""

import json
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# [SỬA] Thay langchain_openai bằng langchain_google_genai
from langchain_google_genai import ChatGoogleGenerativeAI

from graph.state import StudyState
from prompts.templates import QUIZ_PROMPT_MAP

# [SỬA] Dùng Gemini
_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)


def quiz_node(state: StudyState) -> dict:
    print("[quiz]", flush=True)

    topic = state.get("topic", "") or "Python"
    score = state.get("score", 0)

    if score < 30:
        difficulty = "easy"
    elif score < 70:
        difficulty = "medium"
    else:
        difficulty = "hard"

    prompt = ChatPromptTemplate.from_messages([
        ("system", QUIZ_PROMPT_MAP[difficulty]),
        ("human", "Topic: {topic}"),
    ])
    chain = prompt | _llm | StrOutputParser()

    raw = chain.invoke({"topic": topic})

    clean = raw.strip()
    if clean.startswith("```"):
        clean = clean.split("```")[1]
        if clean.startswith("json"):
            clean = clean[4:]
        clean = clean.strip()

    try:
        data = json.loads(clean)
        question = data.get("question", raw)
        answer = str(data.get("answer", ""))
        q_type = data.get("type", "open")
        hint = data.get("hint", "")
    except (json.JSONDecodeError, ValueError):
        question = raw
        answer = ""
        q_type = "open"
        hint = ""

    formatted = f"**Quiz ({difficulty}) — {topic}**\n\n{question}"
    if hint:
        formatted += f"\n\n*Hint available — type /hint if stuck*"

    return {
        "messages": [AIMessage(content=formatted)],
        "pending_answer": answer,
    }