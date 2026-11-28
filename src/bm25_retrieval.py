import json
import re
import sys
from pathlib import Path
import numpy as np
import pymorphy3
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

with open(PROJECT_ROOT / "data" / "chunks" / "chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

morph = pymorphy3.MorphAnalyzer()

ROMAN_TO_Q = {"i": "1", "ii": "2", "iii": "3", "iv": "4"}
WORD_TO_Q = {
    "первый": "1", "первого": "1", "первом": "1", "первым": "1",
    "второй": "2", "второго": "2", "втором": "2", "вторым": "2",
    "третий": "3", "третьего": "3", "третьем": "3", "третьим": "3",
    "четвёртый": "4", "четвертый": "4", "четвёртого": "4", "четвертого": "4",
    "четвёртом": "4", "четвертом": "4", "четвёртым": "4", "четвертым": "4",
}


def normalize_periods(text):
    text = text.lower()
    text = re.sub(
        r"\bQ([1-4])[\s/]*(20\d{2})\b",
        lambda m: f"q{m.group(1)}_{m.group(2)}", 
        text,
        flags=re.IGNORECASE,)
    text = re.sub(
        r"\b(i{1,3}|iv)\s+кв\.?\s*(20\d{2})\b",
        lambda m: f"q{ROMAN_TO_Q[m.group(1)]}_{m.group(2)}",
        text,
    )
    def repl_word(m):
        q = WORD_TO_Q.get(m.group(1))
        if not q:
            return m.group(0)
        return f"q{q}_{m.group(2)}"
    text = re.sub(
        r"\b(первый|первого|первом|первым|"
        r"второй|второго|втором|вторым|"
        r"третий|третьего|третьем|третьим|"
        r"четвёртый|четвертый|четвёртого|четвертого|"
        r"четвёртом|четвертом|четвёртым|четвертым)"
        r"\s+квартал\w*\s+(20\d{2})(?:\s+года)?",
        repl_word,
        text,
    )
    return text
def extract_periods(text):
    normalized = normalize_periods(text)
    found = re.findall(r"\bq[1-4]_\d{4}\b", normalized)
    return set(found)

def tokenize(text):
    text = normalize_periods(text)      
    words = re.findall(r"\w+", text)

    lemmas = []
    for w in words:
        if re.fullmatch(r"q[1-4]_\d{4}", w):
            lemmas.append(w)                
            continue
        if w.isdigit():
            lemmas.append(w)
            continue
        p = morph.parse(w)[0]
        lemmas.append(p.normal_form)
    return lemmas
tokenized_corpus =[tokenize(c["content"]) for c in chunks]
bm25 = BM25Okapi(tokenized_corpus)
chunk_periods = []
for c in chunks:
    periods =extract_periods(c["content"])| extract_periods(c["reporting_period"])
    chunk_periods.append(periods)

def retrieve_bm25(query, k=3):
    query_tokens = tokenize(query)
    query_periods = extract_periods(query)
    scores = bm25.get_scores(query_tokens)
    if query_periods:
        eligible = [i for i, cp in enumerate(chunk_periods) if cp & query_periods]
        if not eligible:
          return []
        eligible_scored = [(i, scores[i]) for i in eligible]
        eligible_scored.sort(key=lambda x: x[1], reverse=True)
        top = eligible_scored[:k]
    else:
        top_idx = np.argsort(scores)[::-1][:k]
        top = [(int(i), float(scores[i])) for i in top_idx]
    results = []
    for rank, (idx, sc)  in enumerate(top, start=1):
        results.append({
            "rank": rank,
            "score": float(sc),
            "document_id": chunks[idx]["document_id"],
            "reporting_period": chunks[idx]["reporting_period"],
            "chunk_id": chunks[idx]["chunk_id"],
            "content": chunks[idx]["content"],
        })
    return results
if __name__ == "__main__":
    c = [x for x in chunks if x["chunk_id"] == "moex_q1_006"][0]
    print("moex_q1_006 periods:", extract_periods(c["content"]))
