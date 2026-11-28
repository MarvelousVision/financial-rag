from hybrid_retrieval import retrieve_hybrid
import os
import sys 
from pathlib import Path
import re
from dotenv import load_dotenv
from groq import Groq
MODEL = "qwen/qwen3.8-27b"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
api_key= os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not set — проверь .env")
client = Groq(
    api_key=api_key,
    timeout=30.0,
    max_retries=2
)
def build_context(results):
    parts = []
    for i,c in enumerate(results, start=1):
        parts.append(f"[Источник {i} | chunk_id: {c['chunk_id']} | period: {c['reporting_period']}]\n"
            f"{c['content']}")
    return "\n\n".join(parts)

def build_prompt(query, context):
    return f"""Ты — финансовый ассистент. Отвечай ИСКЛЮЧИТЕЛЬНО на русском языке.
    Используй ТОЛЬКО предоставленные источники ниже. Не добавляй знания извне.

    ПРАВИЛА:
    1. Ответ — на русском языке.
    2. После каждого утверждения ставь ссылку в формате [chunk_id], например [moex_q1_005].
    3. Если в источниках нет ответа — скажи: "В предоставленных источниках недостаточно информации для ответа."
    4. Не выдумывай числа. Бери только из контекста.
    5. Если числа противоречат друг другу — укажи это и сошлись на источники.
    6. Отвечай кратко и по существу. Если требуется вычисление, укажи формулу, результат и источники.

    ВОПРОС: {query}

    ИСТОЧНИКИ:
    {context}

    ОТВЕТ:"""

def answer_question(query, k=5):
    results = retrieve_hybrid(query, k=k)
    if not results:
        print("В предоставленных источниках недостаточно информации для ответа.")
        return {"query": query, "answer": "В предоставленных источниках недостаточно информации для ответа.", "sources": []}
    context = build_context(results)
    prompt = build_prompt(query, context)
    print("Model:", MODEL)
    print("Prompt length:", len(prompt))
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        max_completion_tokens=2048
    )

    answer = response.choices[0].message.content
    print("\n ОТВЕТ ===")
    print(answer)
    print("\n ИСТОЧНИКИ ===")
    for r in results:
        print(f"- {r['chunk_id']} | {r['reporting_period']} | score={r['score']:.3f}")
    valid_ids = {r["chunk_id"] for r in results}
    cited = set(re.findall(r"\[([a-zA-Z0-9_]+)\]", answer))
    fake = cited - valid_ids
    if fake:
        print(f"\nВыдуманные цитаты: {fake}")
    return {"query": query, "answer": answer, "sources": results}


if __name__ == "__main__":
    tests = [
    "Какой чистый процентный доход в Q1 2025?",      
    "Сравни комиссионные доходы в Q1 2025 и Q1 2024", 
    "Какая погода в Москве?",                        
    "Какая чистая прибыль в Q4 2024?",                 
]
    for q in tests:
        print(f"\n{'='*60}\nВопрос: {q}")
        answer_question(q)