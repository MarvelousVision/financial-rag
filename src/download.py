import requests 
import os
from bs4 import BeautifulSoup


response = requests.get("https://www.moex.com/n90387")
response.raise_for_status()

soup=BeautifulSoup(response.text,"html.parser")


article = soup.find("div", class_="news_text")

if article is None:
    raise RuntimeError(
        "Article container not found. Refusing to fall back to full page."
    )
for tag in article(["script", "style", "noscript", "nav", "footer"]):
    tag.decompose()

tables = article.find_all("table")
print("Tables found:", len(tables))

if tables:
    first_table = tables[0]
    rows = []
    for tr in first_table.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        row= [i.get_text(separator=" ", strip=True) for i in cells]
        if any(row):
            rows.append(row)
    for i, row in enumerate(rows[:3], start=1):
        print(f"Row {i}: {row}")
else:
    print("No tables found in article.")

text = article.get_text(separator="\n", strip=True)
lines=[i.strip() for i in text.splitlines() if i.strip()]
clean_text ="\n".join(lines)

print("Выбранный элемент:", article.name, article.get("class"))
print("Длина извлечённого текста:", len(clean_text))
print(clean_text[:1000])

for i, table in enumerate(tables, start=1):
    md = table_to_markdown(table)
    if md is None:
        print("(skipped: empty or merged)")
    else:
        print(md[:800]) 
