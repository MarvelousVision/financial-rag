import json
import sys
from collections import defaultdict
from pathlib import Path
from retrieve import retrieve as retrieve_dense
from bm25_retrieval import retrieve_bm25


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

with open(PROJECT_ROOT / "data" / "chunks" / "chunks.json", "r", encoding="utf-8") as f:
    _chunks = json.load(f)


_CHUNK_BY_ID = {c["chunk_id"]: c for c in _chunks}

def retrieve_hybrid(query, k=3, top_n=10, C=60):
    dense_results = retrieve_dense(query, k=top_n)
    bm25_results = retrieve_bm25(query, k=top_n)

    rrf_scores = defaultdict(float)

    for rank, r in enumerate(dense_results):
        rrf_scores[r["chunk_id"]] += 1.0 / (C + rank + 1)

    for rank, r in enumerate(bm25_results):
        rrf_scores[r["chunk_id"]] += 1.0 / (C + rank + 1)
    sorted_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]

    results = []
    for rank, (chunk_id, score) in enumerate(sorted_ids, start=1):
        c = _CHUNK_BY_ID[chunk_id]
        results.append({
            "rank": rank,
            "score": score,
            "document_id": c["document_id"],
            "reporting_period": c["reporting_period"],
            "chunk_id": chunk_id,
            "content": c["content"],
        })  
    return results
if __name__ == "__main__":
    for r in retrieve_hybrid(q, k=5):
        print(f"  {r['chunk_id']} | rrf={r['score']:.4f} | {r['reporting_period']}")