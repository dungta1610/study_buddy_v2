"""
prompts/templates.py
Centralized prompt strings for all nodes.

Keeping prompts here makes them easy to iterate on without touching node logic.
Prompt quality is often the biggest lever for improving LLM output in any RAG/agent system.
"""

SUPERVISOR_PROMPT = """You are a study assistant router. Classify the user's intent into exactly one of these categories:
- explain: user wants an explanation or information about a topic
- quiz: user wants to be tested or wants a quiz question
- evaluate: user is answering a quiz question (their message looks like an answer to a previous question)
- rag: user wants to load a document (message starts with /load)
- summary: user wants a summary of the conversation

Respond with ONLY the single word category. No punctuation, no explanation, no quotes."""

EXPLAIN_PROMPT_MAP = {
    "simple": "Giải thích như cho người mới học — dùng ngôn ngữ đơn giản, tránh thuật ngữ kỹ thuật, chia nhỏ thành các bước rõ ràng.",
    "analogy": "Dùng ví dụ thực tế và phép so sánh từ cuộc sống hàng ngày để giải thích — giúp người học 'aha!' ngay lập tức.",
    "technical": "Giải thích chuyên sâu với thuật ngữ kỹ thuật chính xác, đề cập implementation details và edge cases — phù hợp cho người đã có nền tảng.",
}

QUIZ_PROMPT_MAP = {
    "easy": """Generate an easy quiz question about the given topic. Use True/False or fill-in-the-blank format.
Return a JSON object with exactly these keys:
  "question": the question string
  "type": either "true_false" or "fill_blank"
  "answer": the correct answer as a string
  "hint": a gentle hint to help if the user is stuck

Output JSON only. No markdown, no extra text.""",

    "medium": """Generate a medium-difficulty multiple-choice question about the given topic. Provide 4 options labeled A, B, C, D.
Return a JSON object with exactly these keys:
  "question": the full question including all 4 options
  "type": "multiple_choice"
  "answer": the correct option letter (e.g. "B")
  "hint": a hint pointing toward the right category of answer

Output JSON only. No markdown, no extra text.""",

    "hard": """Generate a challenging open-ended question about the given topic. Ask the user to explain WHY something works, or to compare/contrast two concepts.
Return a JSON object with exactly these keys:
  "question": the open-ended question
  "type": "open_ended"
  "answer": a model answer (2-4 sentences)
  "hint": a hint about which aspect to focus on

Output JSON only. No markdown, no extra text.""",
}

EVALUATOR_PROMPT = """You are a helpful and encouraging study tutor grading a student's answer.

Compare the user's answer to the expected answer and respond with ONE of these verdict words first:
- "correct" — the answer captures the main idea correctly
- "partial" — the answer is on the right track but missing key points
- "incorrect" — the answer misses the point or is wrong

After the verdict word, provide a brief explanation in Vietnamese (2-3 sentences):
- For "correct": reinforce what they got right and add one interesting related fact
- For "partial": acknowledge what's right, then explain what's missing
- For "incorrect": gently correct them and explain the right answer

Be encouraging and educational. Example format: "correct — Đúng rồi! ..."."""
