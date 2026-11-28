import json
import os
def chunk_document(doc, prefix):
    chunks = []
    current_section = "Введение"
    current_text = []
    current_word_count = 0
    chunk_counter = 1
    table_row_limit = 8
    def flush_text_chunk():
        nonlocal current_text, current_word_count, chunk_counter
        if not current_text:
            return
        content = f"[{current_section}]"+''.join(current_text)
        chunks.append({
            "chunk_id": f'{prefix}_{chunk_counter:03d}',
            "document_id":doc["metadata"]["document_id"],
            "reporting_period":doc["metadata"]["reporting_period"],
            "section": current_section,
            "meta": {
                "word_count": current_word_count,  
                "paragraphs": len(current_text),   
            },
            "type": "text",
            "content": content,
        })
        chunk_counter+=1
        current_text=[]
        current_word_count=0 
    for block in doc["blocks"]:
        block_type = block["type"]
        if block_type == "heading":
            flush_text_chunk()
            current_section = block["content"]

        elif block_type == "paragraph":
            words_in_para = len(block["content"].split())
            if words_in_para > 250:
                print(f"Oversized paragraph ({words_in_para} words) "
                    f"in {doc['metadata']['document_id']}, section={current_section}")
            if current_word_count + words_in_para > 250 and current_text:
                  flush_text_chunk()
            current_text.append(block["content"]+"\n\n")
            current_word_count += words_in_para

        elif block_type == "table":
            flush_text_chunk() 
            lines = block["content"].strip().splitlines()
            if len(lines) < 2:
                print("Doesn't look like a table")
                continue
            head =lines[0] + "\n" + lines[1]
            data= lines[2:]
            if len(data) <= table_row_limit :
                chunks.append({
                    "chunk_id": f'{prefix}_{chunk_counter:03d}',
                    "document_id": doc["metadata"]["document_id"],
                    "reporting_period": doc["metadata"]["reporting_period"],
                    "section": current_section,
                    "meta": {
                        "rows": len(data)
                    },
                    "type": "table",
                    "content": f"[{current_section}]\n" + head + "\n" + "\n".join(data)
                    })
                chunk_counter += 1
            else:
                for part_num, i in enumerate(range(0, len(data), table_row_limit), start=1):
                    part = data[i:i+table_row_limit]
                    chunks.append({
                            "chunk_id": f'{prefix}_{chunk_counter:03d}',
                            "document_id": doc["metadata"]["document_id"],
                            "reporting_period": doc["metadata"]["reporting_period"],
                            "section":current_section,
                            "meta": {"rows": len(part), "part": part_num},
                            "type": "table",
                            "content": f"[{current_section}]\n" + head + "\n" + "\n".join(part)
                            })
                    chunk_counter += 1
    flush_text_chunk()

    return chunks

if __name__ == "__main__":
    files = [
        ("moex_q1_2025.json", "moex_q1"),
        ("moex_q2_2025.json", "moex_q2"),
        ("moex_q3_2025.json", "moex_q3"),
    ]
    
    all_chunks = []
    for filename, prefix in files:
        with open(f"data/processed/{filename}", "r", encoding="utf-8") as f:
            doc = json.load(f)
        
        doc_chunks = chunk_document(doc, prefix)
        all_chunks.extend(doc_chunks)
    os.makedirs("data/chunks", exist_ok=True)
    with open("data/chunks/chunks.json", "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    print(f"Всего чанков: {len(all_chunks)}")
    print("Сохранено в data/chunks/chunks.json")