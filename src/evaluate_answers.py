import json, time
from pathlib import Path
from rag_pipeline import answer_question
import re
import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
with open (PROJECT_ROOT / "data" / "evaluation" / "questions_test.json",encoding="utf-8") as f:
    questions= json.load(f)

RESULTS_PATH = PROJECT_ROOT / "data" / "evaluation" / "answer_results_test.json"
if RESULTS_PATH.exists():
    with open(RESULTS_PATH, encoding="utf-8") as f:
        existing = json.load(f)
    done_ids = {r["id"] for r in existing if r.get("status") == "ok"}
else:
    existing = []
    done_ids = set()
results = existing[:]
for q in questions:
    qid = q["id"]
    if qid in done_ids:
        continue
    print(f"→ {qid}: {q['question']}", flush=True)
    start = time.perf_counter()
    status = "ok"
    try:
        out = answer_question(q["question"], k=5)
    except Exception as e:
        status = f"error: {type(e).__name__}"
        out = {"answer": None, "sources": []}
        print(f"{qid} упал: {e}")
    latency = time.perf_counter() - start
    generated = out.get("answer") or ""
    cited = re.findall(r"\[([a-zA-Z0-9_]+)\]", generated)
    retrieved = [s["chunk_id"] for s in out.get("sources", [])]
    record = {
        "id": qid,
        "question": q["question"],
        "category": q.get("category", "unknown"),
        "answerable": q.get("answerable", True),
        "expected_answer": q.get("expected_answer"),
        "generated_answer": generated,
        "retrieved_chunk_ids": retrieved,
        "cited_chunk_ids": cited,
        "latency_seconds": round(latency, 2),
        "status": status,
    }

    results = [r for r in results if r["id"] != qid] 
    results.append(record)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

meta = {
        "model": "qwen/qwen3.8-27b",       
        "retrieval_method": "hybrid",      
        "k": 5,
        "questions_file": "questions_test.json",
        "date": datetime.datetime.now().isoformat(),
    }
with open(PROJECT_ROOT / "data" / "evaluation" / "answers_meta_test.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)