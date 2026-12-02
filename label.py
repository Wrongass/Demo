import csv
import os
import sys

from logs_util import load_rows
from prompts import CRITERION

LABELS = "labels.csv"

versions = ["v1", "v2"] if "--v2" in sys.argv else ["v1"]

done = set()
if os.path.exists(LABELS):
    with open(LABELS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            done.add((int(r["id"]), r["version"]))
else:
    with open(LABELS, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(["id", "version", "label", "rule"])

todo = []
for v in versions:
    for r in load_rows(v):
        if (r["id"], r["version"]) not in done:
            todo.append(r)

total = len(todo) + len(done)
print(f"Размечено {len(done)}, осталось {len(todo)}.")

for i, r in enumerate(todo):
    print()
    print("=" * 70)
    print(CRITERION)
    print("-" * 70)
    print(f"[{len(done) + i + 1}/{total}] id={r['id']} версия={r['version']}")
    print()
    print("КЛИЕНТ:", r["text"])
    print()
    print("ОТВЕТ БОТА:", r["answer"])
    print()
    while True:
        a = input("y хороший, 1/2/3 нарушенное правило, s пропустить, q выйти: ").strip().lower()
        if a in ("y", "1", "2", "3", "s", "q"):
            break
    if a == "q":
        print("Сохранено, можно продолжить позже.")
        break
    if a == "s":
        continue
    label, rule = ("PASS", "0") if a == "y" else ("FAIL", a)
    with open(LABELS, "a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow([r["id"], r["version"], label, rule])
else:
    print()
    print("Готово, все ответы размечены.")
