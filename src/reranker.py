from sentence_transformers import CrossEncoder
import json, time 
from hybrid_retrieval import retrieve_hybrid
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")

with open("data/chunks/chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)

def retrieve_reranked(query, k=3, top_n=10):
    candidates = retrieve_hybrid(query, k=top_n)
    if not candidates:
            return []
    pairs = [(query, c["content"]) for c in candidates]
    scores = reranker.predict(pairs)
    ranked = list(zip(candidates, scores))
    ranked.sort(key=lambda x: x[1], reverse=True)
    results = []
    for rank, (c, score) in enumerate(ranked[:k], start=1):
        results.append({
            "rank": rank,
            "score": float(score),
            "rrf_score": c.get("score"),    
            "document_id": c["document_id"],
            "reporting_period": c["reporting_period"],
            "chunk_id": c["chunk_id"],
            "content": c["content"],
        })
    return results