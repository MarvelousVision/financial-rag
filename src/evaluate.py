import sys 
from collections import Counter
import json, time 
from pathlib import Path 
from collections import defaultdict
from hybrid_retrieval import retrieve_hybrid 
from reranker import retrieve_reranked

from retrieve import retrieve as retrieve_dense
from bm25_retrieval import retrieve_bm25

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

with open(PROJECT_ROOT / "data" / "evaluation" / "questions_test.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

def get_evidence(q):
    ids = list(q.get("relevant_chunk_ids", []))
    ids += list(q.get("alternative_evidence_chunk_ids", []))
    return ids

def first_hit_rank(evidence, results):
    evidence_set = set(evidence)
    for i, r in enumerate(results):
        if r["chunk_id"] in evidence_set:
            return i
    return None
def evaluate(answerable, retrieve_fn,  k=3):
    per_cat = defaultdict(lambda: {'n': 0, 'hit1': 0, 'hit3': 0, 'rr': 0.0})
    misses=[]
    latencies = []
    counter = Counter()
    for q in answerable:
        print(f"Processing: {q['question']}", flush=True)
        cat = q.get("category", "unknown")
        start = time.perf_counter()
        results = retrieve_fn(q["question"], k=k)

        elapsed = time.perf_counter() - start
        latencies.append(elapsed)
        print("Retrieval completed", flush=True)
        evidence = get_evidence(q) 
        rank = first_hit_rank(evidence, results)
        per_cat[cat]["n"] += 1

        for r in results:
            counter[r["chunk_id"]] += 1
        if rank is not None and rank < 1:
            per_cat[cat]["hit1"] += 1
        if rank is not None and rank < 3:
            per_cat[cat]["hit3"] += 1
            per_cat[cat]["rr"] += 1.0 / (rank + 1)

        
        if rank is None:
            misses.append({
                "question": q["question"],
                "category": cat,
                "evidence": evidence,
                "returned": [r["chunk_id"] for r in results],
            })

    for chunk_id, freq in counter.most_common(10):
        print(chunk_id, freq)
    total = {"n": 0, "hit1": 0, "hit3": 0, "rr": 0.0}
    for cat, m in sorted(per_cat.items()):
        n = m["n"]
        print(f"[{cat}]  вопросов: {n}")
        print(f"  Hit@1: {m['hit1']/n:.2f}   Hit@3: {m['hit3']/n:.2f}   MRR@3: {m['rr']/n:.2f}")
        total["n"] += n
        total["hit1"] += m["hit1"]
        total["hit3"] += m["hit3"]
        total["rr"] += m["rr"]
    n = total["n"]
    print(f"  TOTAL   n={n}   Hit@1={total['hit1']/n:.2f}   Hit@3={total['hit3']/n:.2f}   MRR@3={total['rr']/n:.2f}")
    print(f"  Misses: {len(misses)}")
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    return {"total": total, "misses": misses, "latency": avg_latency}
if __name__ == "__main__":
    answerable = [q for q in questions if q.get("answerable", True)]

    results_dense = evaluate(answerable, retrieve_dense)
    results_bm25 = evaluate(answerable, retrieve_bm25)
    results_hybrid = evaluate(answerable, retrieve_hybrid)
    results_reranked= evaluate(answerable,retrieve_reranked)

    print("\n=== SUMMARY ===")
    print(f"{'Method':<15} {'Hit@1':>7} {'Hit@3':>7} {'MRR@3':>7} {'Latency':>10}")
    print("-" * 52)
    for label, r in (
        ("dense", results_dense),
        ("bm25", results_bm25),
        ("hybrid", results_hybrid),
        ("reranked", results_reranked),
    ):
        n = r["total"]["n"]
        print(f"{label:<15} "
              f"{r['total']['hit1']/n:>7.2f} "
              f"{r['total']['hit3']/n:>7.2f} "
              f"{r['total']['rr']/n:>7.2f} "
              f"{r['latency']:>9.2f}s")