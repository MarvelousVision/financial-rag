import json
import os
import requests
from bs4 import BeautifulSoup
import re

def table_to_markdown(table):
    rows = table.find_all("tr")
    data = []
    for tr in rows:
        cells = tr.find_all(["th", "td"])
        row = []
        for i in cells:
            rowspan_str = i.get("rowspan")
            if rowspan_str and int(rowspan_str) > 1:
                raise ValueError("Unsupported rowspan > 1")
            text = i.get_text(separator=" ", strip=True)
            text = text.replace("|", "\\|")
            colspan_str = i.get("colspan")
            if colspan_str:
                span = int(colspan_str) 
                row.append(text)        
                row.extend([""] * (span - 1))
            else:
               row.append(text) 
        
        if any(row):      
            data.append(row)

    if not data:
        return None 

    n_cols = len(data[0])
    lines = []
    header = data[0]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * n_cols)
    for row in data[1:]:
        if len(row) < n_cols:
            row = row + [""] * (n_cols - len(row))
        elif len(row) > n_cols:
            raise ValueError("Row has more columns than the header! Aborting to prevent data corruption.")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_document(soup, metadata):
    article = soup.find("div", class_="news_text")
    if not article:
        raise ValueError("Article container not found")
    blocks = []
    for element in article.find_all(["p", "h1", "h2", "h3", "h4", "table", "li"]):
        check_text = re.sub(r"\s+", " ", element.get_text(strip=True)).lower()
        if "контакты для дополнительной информации" in check_text or "информация для редакторов" in check_text:
            break
        if element.name == "table":
            md_table = table_to_markdown(element)
            if not md_table:                      
                continue
            if "Инвесторы" in md_table or "СМИ" in md_table: 
                continue
            blocks.append({"type": "table", "content": md_table}) 
        else:
            text = element.get_text(separator=" ", strip=True)
            text = re.sub(r"\s+", " ", text).strip()
            if not text:
                continue
            is_heading = False
            if element.name in ["h1", "h2", "h3", "h4"]:
                is_heading = True
            elif element.name == "p":
                bold_tag = element.find(["b", "strong"])
                if bold_tag:
                    bold_text = bold_tag.get_text(strip=True)
                    if len(bold_text) > len(text) * 0.8:
                        is_heading = True
            if is_heading:
                blocks.append({"type": "heading", "content": text})
            else:
                blocks.append({"type": "paragraph", "content": text})
    return {
        "metadata": metadata,
        "blocks": blocks
    }
if __name__ == "__main__":
    documents_config = [
        {
            "url": "https://www.moex.com/n90387",
            "doc_id": "moex_n90387",
            "period": "Q1 2025",
            "out_name": "moex_q1_2025.json"
        },
        {
            "url": "https://www.moex.com/n93073",
            "doc_id": "moex_n93073",
            "period": "Q2 2025",
            "out_name": "moex_q2_2025.json"
        },
        {
            "url": "https://www.moex.com/n95601",
            "doc_id": "moex_n95601",
            "period": "Q3 2025",
            "out_name": "moex_q3_2025.json"
        }
    ]

    for cfg in documents_config:
        raw_path = f"data/raw/{cfg['doc_id']}.html"
        if os.path.exists(raw_path):
            with open(raw_path, "r", encoding="utf-8") as f:
                html = f.read()
        else:
            print(f"Скачиваем с сайта: {cfg['url']}")
            response = requests.get(cfg["url"])
            response.raise_for_status()
            html = response.text
            os.makedirs("data/raw", exist_ok=True)
            with open(raw_path, "w", encoding="utf-8") as f:
                f.write(html)   
        soup = BeautifulSoup(html, "html.parser")
        metadata={
            "document_id": cfg["doc_id"],
            "title": soup.title.get_text(strip=True) if soup.title else "Unknown",
            "source_url": cfg["url"],
            "reporting_period": cfg["period"]

        }
        doc = build_document(soup,metadata)
        os.makedirs("data/processed", exist_ok=True)
        out_path = "data/processed/"+cfg["out_name"]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
        print(f"[{cfg['period']}] Total blocks: {len(doc['blocks'])}")
