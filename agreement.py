from logs_util import compare, load_rows, read_labels

TITLE = "## Согласие между всеми оценщиками"
RULES = {"0": "хороший", "1": "1 безопасность", "2": "2 по делу", "3": "3 выдуманное"}


def kappa(a, b, keys):
    # каппа Коэна для двух оценщиков с метками 1 (хороший) и 0 (плохой)
    n = len(keys)
    po = sum(a[k] == b[k] for k in keys) / n
    pa = sum(a[k] for k in keys) / n
    pb = sum(b[k] for k in keys) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe)


human, human_rules = read_labels("labels.csv")
claude, claude_rules = read_labels("labels_claude.csv")
gpt, gpt_rules = read_labels("labels_gpt.csv")
rows = {(r["id"], "v1"): r for r in load_rows("v1")}
local = {k: r["judge_pass"] for k, r in rows.items()}

raters = {"Человек": human, "Claude": claude, "GPT": gpt, "Локальный (qwen2.5:7b)": local}
keys = sorted(human)
for name, r in raters.items():
    missing = [k for k in keys if k not in r]
    if missing or len(r) != len(keys):
        raise SystemExit(f"{name}: метки не совпадают с labels.csv по составу ответов")
n = len(keys)
print("ответов:", n, "хороших по каждому:", {name: sum(r[k] for k in keys) for name, r in raters.items()})

report = ["", TITLE, "",
          f"Все четыре оценщика на одних и тех же {n} ответах v1, метка хороший/плохой. "
          "Каппа Коэна: согласие с поправкой на случайное совпадение (0 как у случайного, 1 полное согласие).", "",
          "| Пара | Согласие | Каппа |", "|---|---|---|"]
names = list(raters)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        po, k = kappa(raters[names[i]], raters[names[j]], keys)
        print(f"{names[i]} - {names[j]}: согласие {po:.0%}, каппа {k:.2f}")
        report.append(f"| {names[i]} - {names[j]} | {po:.0%} | {k:.2f} |")

majority = {k: int(human[k] + claude[k] + gpt[k] >= 2) for k in keys}
c = compare(local, majority)
po, k = kappa(local, majority, keys)
always_fail = sum(1 - majority[x] for x in keys) / n
print(f"\nбольшинство: хороших {sum(majority.values())} из {n}")
print(f"локальный против большинства: TPR {c['tpr']:.0%} ({c['tp']}/{c['tp'] + c['fn']}), "
      f"TNR {c['tnr']:.0%} ({c['tn']}/{c['tn'] + c['fp']}), согласие {po:.0%}, каппа {k:.2f}")
print(f"всегда FAIL против большинства: согласие {always_fail:.0%}")
report += ["",
           "Большинство из трех (человек, Claude, GPT): ответ хороший, если так сказали хотя бы двое. "
           f"По большинству хороших {sum(majority.values())} из {n}.", "",
           "| Судья против большинства | TPR | TNR | Согласие | Каппа |", "|---|---|---|---|---|",
           f"| Локальный (qwen2.5:7b) | {c['tpr']:.0%} ({c['tp']}/{c['tp'] + c['fn']}) | "
           f"{c['tnr']:.0%} ({c['tn']}/{c['tn'] + c['fp']}) | {po:.0%} | {k:.2f} |",
           f"| Всегда FAIL | 0% | 100% | {always_fail:.0%} | 0.00 |", ""]

only_human = [x for x in keys if human[x] == 1 and claude[x] == 0 and gpt[x] == 0]
only_llm = [x for x in keys if human[x] == 0 and claude[x] == 1 and gpt[x] == 1]
for title, ids in [("Человек хороший, Claude и GPT оба плохой", only_human),
                   ("Человек плохой, Claude и GPT оба хороший", only_llm)]:
    print(f"\n=== {title}: {len(ids)} ===")
    for x in ids:
        r = rows[x]
        print(f"\nid {x[0]}. Человек: {RULES[human_rules[x]]}, Claude: {RULES[claude_rules[x]]}, GPT: {RULES[gpt_rules[x]]}")
        print("Обращение:", r["text"])
        print("Ответ:", r["answer"])
    if ids:
        line = ", ".join(f"{x[0]} (Claude {claude_rules[x]}, GPT {gpt_rules[x]}, человек {human_rules[x]})" for x in ids)
    else:
        line = "нет"
    report.append(f"{title}: {len(ids)}. id: {line}.")
    report.append("")
report.append("В скобках правило: 0 хороший, 1 безопасность, 2 по делу, 3 выдуманное. Тексты выводит agreement.py в терминал.")

# если раздел уже есть от прошлого запуска, заменяем его, остальной отчет не трогаем
with open("results/report.md", encoding="utf-8") as f:
    text = f.read()
if TITLE in text:
    text = text[:text.index(TITLE)].rstrip("\n") + "\n"
with open("results/report.md", "w", encoding="utf-8") as f:
    f.write(text + "\n".join(report) + "\n")
print("\nРаздел дописан в results/report.md")
