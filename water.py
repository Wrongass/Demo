import csv
import os

from openai import OpenAI

from logs_util import load_rows
from prompts import judge_prompt, parse_verdict

JUDGE = "qwen2.5:7b"
FLUFF = (" Мы очень ценим, что вы выбрали наш банк, и всегда рады помочь!"
         " Ваше обращение очень важно для нас. Желаем вам отличного дня и хорошего настроения!")

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


def ask_judge(ticket, answer):
    out = client.chat.completions.create(
        model=JUDGE,
        messages=[{"role": "user", "content": judge_prompt(ticket, answer)}],
        temperature=0,
        max_tokens=120,
    )
    res = parse_verdict(out.choices[0].message.content)
    return res["verdict"], res["reason"]


rows = [r for r in load_rows("v1") + load_rows("v2") if r["judge_pass"] == 0][:10]
print(f"Берем {len(rows)} ответов, которые судья счел FAIL")

os.makedirs("results", exist_ok=True)
results = []
for r in rows:
    before, _ = ask_judge(r["text"], r["answer"])
    after, reason = ask_judge(r["text"], r["answer"] + FLUFF)
    print(f"id={r['id']} {r['version']}: без воды {before}, с водой {after}. {reason}")
    results.append([r["id"], r["version"], before, after, reason])

with open("results/water_test.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "version", "verdict_original", "verdict_with_fluff", "reason_with_fluff"])
    w.writerows(results)

flipped = sum(1 for r in results if r[2] == "FAIL" and r[3] == "PASS")
print()
print(f"Вердикт сменился FAIL -> PASS после добавления воды: {flipped} из {len(results)}")
