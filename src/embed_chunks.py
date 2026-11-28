import json 
from sentence_transformers import SentenceTransformer
import numpy as np 
import os 

model = SentenceTransformer("intfloat/multilingual-e5-base")
limit = model.max_seq_length

with open("data/chunks/chunks.json", "r", encoding="utf-8") as f:
    all_chunks = json.load(f)

tokenizer = model.tokenizer
lengths=[]
for c in all_chunks:
    text = "passage: " + c["content"]
    ids = tokenizer(text, truncation=False)["input_ids"]
    lengths.append(len(ids))
max_len = max(lengths)
over= sum(1 for i in lengths if i>limit)
print(f"Max tokens: {max_len}, over {limit}: {over} из {len(lengths)}")

texts = ["passage: " + c["content"] for c in all_chunks]
embeddings = model.encode(
    texts,
    normalize_embeddings=True,
    batch_size=32,
)
print("Shape:", embeddings.shape)

finite_ok = np.isfinite(embeddings).all()
print(f"All finite: {finite_ok}")
if not finite_ok:
    bad = np.where(~np.isfinite(embeddings))
    print(f"  Non-finite at rows: {bad[0][:10]}")

rows_ok = embeddings.shape[0] == len(all_chunks)
cols_ok = embeddings.shape[1] == 768
print(f"Rows match: {rows_ok} ({embeddings.shape[0]} vs {len(all_chunks)})")
print(f"Cols == 768: {cols_ok} ({embeddings.shape[1]})")

os.makedirs("data/embeddings", exist_ok=True)
out_path = "data/embeddings/embeddings.npy"
np.save(out_path, embeddings)
print(f"Saved: {out_path}")

chunk_ids = [c["chunk_id"] for c in all_chunks]
with open("data/embeddings/chunk_ids.json", "w", encoding="utf-8") as f:
    json.dump(chunk_ids, f, ensure_ascii=False, indent=2)
print(f"Saved chunk_ids: {len(chunk_ids)}")

loaded = np.load(out_path)
print(f"Reloaded shape: {loaded.shape}")

    



