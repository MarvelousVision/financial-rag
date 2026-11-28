import json 
from sentence_transformers import SentenceTransformer
import numpy as np

model =  SentenceTransformer("intfloat/multilingual-e5-base")
with open("data/chunks/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)
with open("data/embeddings/chunk_ids.json", "r", encoding="utf-8") as f:
    chunk_ids = json.load(f)
embeddings = np.load("data/embeddings/embeddings.npy")

assert len(chunks) == len(chunk_ids) == len(embeddings), "Length mismatch"
assert [c["chunk_id"] for c in chunks] == chunk_ids, "chunk_id order mismatch"
assert embeddings.shape[1] == 768, "Wrong embedding dim"

def retrieve(query, k=3):
    query_emb = model.encode(
        ["query: " + query],
        normalize_embeddings=True,
    )[0]
    scores = embeddings @ query_emb
    top_idx = np.argsort(scores)[::-1][:k]
    results = []
    for rank, idx in enumerate(top_idx,  start=1):
        chunk = chunks[idx]
        assert chunk["chunk_id"] == chunk_ids[idx], "Index desync!"
        results.append({
            "rank": rank,
            "score": float(scores[idx]),
            "document_id": chunk["document_id"],
            "reporting_period": chunk["reporting_period"],
            "chunk_id": chunk["chunk_id"],
            "content": chunk["content"],
        })
    return results
def print_results(query, results):
    for r in results:
        print(f"Rank {r['rank']} | Score: {r['score']:.3f} | "
              f"{r['document_id']} | {r['reporting_period']} | {r['chunk_id']}")
        preview = r["content"][:300].replace("\n", " ")
        print(f"  {preview}...")
if __name__ == "__main__":
    
    for q in queries:
        print_results(q, retrieve(q, k=3))




