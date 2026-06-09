"""
main.py
Entry point for Study Buddy v2 — Adaptive Learning Agent.

LangGraph Concept: graph.stream() + Checkpointing
graph.stream(input, config, stream_mode="updates") returns an iterator of
{node_name: state_updates} dicts, one per node that executes. We iterate over
these to print each node's response as soon as it's ready.

The config dict with thread_id enables persistence: the same thread_id always
resumes the same conversation from the last checkpoint, so the score and
doc_context survive across turns without any manual save/load logic.
"""

import os
import sys
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

# [SỬA] Thay langchain_openai bằng langchain_google_genai
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# [SỬA] Kiểm tra GOOGLE_API_KEY thay vì OPENAI_API_KEY
if not os.getenv("GOOGLE_API_KEY"):
    print("Error: GOOGLE_API_KEY is not set. Create a .env file with your key.")
    sys.exit(1)

from graph.graph_builder import build_graph, config  # noqa: E402

_HELP = """
Commands:
  /load <path>               — load a document into RAG context
  /style simple|analogy|technical  — change explanation style
  /score                     — show current score
  /quit                      — exit

Interaction:
  Ask anything              → explain node
  "quiz me on X"            → quiz node
  Type your quiz answer     → evaluator node
"""


def main() -> None:
    print("Study Buddy v2 — Adaptive Learning Agent")
    print('Type /help for commands, or just ask something like "explain Python GIL"')
    print()

    # [SỬA] Dùng Gemini thay OpenAI
    _llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-preview-05-20")  # noqa: F841
    graph = build_graph()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            break

        if not user_input:
            continue

        if user_input == "/quit":
            print("Tạm biệt!")
            break

        if user_input == "/help":
            print(_HELP)
            continue

        if user_input == "/score":
            snapshot = graph.get_state(config)
            score = snapshot.values.get("score", 0) if snapshot else 0
            print(f"Score: {score}/100\n")
            continue

        for chunk in graph.stream(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
            stream_mode="updates",
        ):
            for node_name, updates in chunk.items():
                if node_name in ("__end__", "supervisor"):
                    continue

                for msg in updates.get("messages", []):
                    if hasattr(msg, "content") and msg.content:
                        print(f"\n{msg.content}\n")

                if node_name == "evaluator" and updates.get("score") is not None:
                    print(f"Score: {updates['score']}/100\n")


if __name__ == "__main__":
    main()