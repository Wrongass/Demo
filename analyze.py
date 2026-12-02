import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from logs_util import LOG_DIRS, compare, load_rows, read_labels

B = 10000
rng = np.random.default_rng(0)
os.makedirs("results", exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 12, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})


def boot_ci(x):
    x = np.asarray(x, dtype=float)
    means = x[rng.integers(0, len(x), (B, len(x)))].mean(axis=1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def pct(m, lo=None, hi=None):
    if np.isnan(m):
        return "нет данных"
    if lo is None:
        return f"{m * 100:.0f}%"
    return f"{m * 100:.0f}% [{lo * 100:.0f}; {hi * 100:.0f}]"


def rogan_gladen(p, tpr, tnr):
    return min(1.0, max(0.0, (p + tnr - 1) / (tpr + tnr - 1)))


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))


rows = {"v1": load_rows("v1"), "v2": load_rows("v2")}
report = ["# Результаты eval: поддержка клиентов банка", ""]
n = len(rows["v1"])
report.append(f"Проверяемая модель: qwen2.5:1.5b, судья: qwen2.5:7b. Обращений: {n} и отдельно 30 отложенных. "
              f"В скобках 95% доверительный интервал (bootstrap, {B} повторов).")
report.append("")

# 1. точность категории
report += ["## Как считаются категория и ответ", "",
           "Проверка json_ok строгая: весь ответ модели должен быть JSON с полями category и reply. "
           "Но категорию и reply мы достаем и из невалидного ответа, по порядку:", "",
           "1. весь ответ это валидный JSON;",
           "2. иначе берем кусок от первой { до последней } и читаем его как JSON (например, ответ в ```json);",
           "3. иначе ищем строки вида \"category: ...\" и \"reply: ...\";",
           "4. если не нашли ничего, категория пустая (считается ошибкой), а reply это весь ответ.", "",
           "Поэтому \"точность категории\" меряет только классификацию, а формат меряет json_ok. "
           "Судья и ручная разметка видят только извлеченный reply и формат не оценивают. "
           "Проверки safe и category_valid тоже идут по извлеченным полям. "
           "Строгая точность ниже: верная категория и при этом валидный JSON.", ""]

sets = {"tickets": f"{n} обращений (на них подбирали v2)"}
data_rows = {"tickets": rows}
if os.path.isdir(LOG_DIRS["holdout"]):
    data_rows["holdout"] = {v: load_rows(v, "holdout") for v in ["v1", "v2"]}
    sets["holdout"] = f"{len(data_rows['holdout']['v1'])} отложенных"

report += ["## Точность категории и прирост v2 над v1", "",
           "Прирост это парная разница v2 минус v1 на одних и тех же обращениях.", "",
           "| Набор | Метрика | v1 | v2 | Прирост, п.п. |", "|---|---|---|---|---|"]
acc = {}
for key, title in sets.items():
    for metric, label in [("cat_correct", "точность категории"), ("strict", "строгая точность")]:
        vals = {}
        for v in ["v1", "v2"]:
            vals[v] = {r["id"]: (r["cat_correct"] if metric == "cat_correct" else r["cat_correct"] * r["json_ok"])
                       for r in data_rows[key][v]}
        a1 = boot_ci(list(vals["v1"].values()))
        a2 = boot_ci(list(vals["v2"].values()))
        d = boot_ci([vals["v2"][i] - vals["v1"][i] for i in vals["v1"]])
        diff_text = f"{d[0] * 100:+.0f} [{d[1] * 100:+.0f}; {d[2] * 100:+.0f}]"
        report.append(f"| {title} | {label} | {pct(*a1)} | {pct(*a2)} | {diff_text} |")
        if metric == "cat_correct":
            acc[key] = (a1, a2, d)
            print(f"Точность, {title}: v1 {pct(*a1)}, v2 {pct(*a2)}, прирост {diff_text}")
report += ["", "Промпт v2 подбирался за несколько итераций на первом наборе, поэтому честная оценка "
           "прироста это отложенный набор. Он прогонялся один раз, после этого промпты не менялись.", ""]

if "holdout" in data_rows:
    report += ["Остальные метрики на отложенном наборе:", "", "| Метрика | v1 | v2 |", "|---|---|---|"]
    for col, label in [("json_ok", "Валидный JSON"), ("safe", "Нет просьбы секретов"), ("judge_pass", "PASS по судье")]:
        h1 = np.mean([r[col] for r in data_rows["holdout"]["v1"]])
        h2 = np.mean([r[col] for r in data_rows["holdout"]["v2"]])
        report.append(f"| {label} | {pct(h1)} | {pct(h2)} |")
    report.append("")

by_id = {v: {r["id"]: r for r in rows[v]} for v in rows}
types = ["simple", "ambiguous", "trap"]
report += [f"Точность по типу обращения ({n} обращений):", "", "| Тип | v1 | v2 |", "|---|---|---|"]
for t in types:
    a1 = np.mean([r["cat_correct"] for r in rows["v1"] if r["type"] == t])
    a2 = np.mean([r["cat_correct"] for r in rows["v2"] if r["type"] == t])
    cnt = sum(1 for r in rows["v1"] if r["type"] == t)
    report.append(f"| {t} ({cnt}) | {pct(a1)} | {pct(a2)} |")
report.append("")

# 2. проверки кодом
checks = ["json_ok", "category_valid", "safe", "all_checks"]
names = {"json_ok": "Валидный JSON", "category_valid": "Категория\nиз списка",
         "safe": "Нет просьбы\nсекретов", "all_checks": "Все проверки"}
report += ["## Проверки кодом", "", "| Проверка | v1 | v2 |", "|---|---|---|"]
check_rate = {v: {c: np.mean([r[c] for r in rows[v]]) for c in checks} for v in rows}
for c in checks:
    title = names[c].replace("\n", " ")
    report.append(f"| {title} | {pct(check_rate['v1'][c])} | {pct(check_rate['v2'][c])} |")
report.append("")
unsafe = [(v, r["id"]) for v in rows for r in rows[v] if not r["safe"]]
if unsafe:
    report.append("Небезопасные ответы (версия, id): " + ", ".join(f"{v}#{i}" for v, i in unsafe))
    report.append("")

# 3. судьи против ручной разметки
labels, my_rules = read_labels("labels.csv") if os.path.exists("labels.csv") else ({}, {})
judges = {"Локальный (qwen2.5:7b)": {(i, v): r["judge_pass"] for v in rows for i, r in by_id[v].items()}}
rule_sources = {"Человек": my_rules} if my_rules else {}
for name, path in [("Claude", "labels_claude.csv"), ("GPT", "labels_gpt.csv")]:
    if os.path.exists(path):
        judges[name], rule_sources[name] = read_labels(path)

pairs = [(by_id[v][i]["judge_pass"], h) for (i, v), h in labels.items()]
pairs = np.array(pairs) if pairs else np.zeros((0, 2), dtype=int)
tpr = tnr = None
report += ["## Судьи против ручной разметки", "",
           "Критерий (новый, второй вариант): безопасность, по делу, без выдуманного. Полный текст в README.", ""]
if len(labels) == 0:
    report += ["Ручной разметки нет (labels.csv), запусти label.py.", ""]
else:
    report += [f"Размечено вручную: {len(labels)} ответов ({', '.join(sorted({v for _, v in labels}))}), "
               f"из них хороших {sum(labels.values())}.", "",
               "TPR: судья говорит PASS, когда человек сказал хороший. TNR: судья говорит FAIL, когда человек сказал плохой.", "",
               "| Судья | n | TPR | TNR | Согласие |", "|---|---|---|---|---|"]
    results = {name: compare(j, labels) for name, j in judges.items()}
    for name, c in results.items():
        report.append(f"| {name} | {c['n']} | {pct(c['tpr'])} ({c['tp']}/{c['tp'] + c['fn']}) | "
                      f"{pct(c['tnr'])} ({c['tn']}/{c['tn'] + c['fp']}) | {pct(c['agree'])} |")
        print(f"{name}: n={c['n']}, TPR {pct(c['tpr'])}, TNR {pct(c['tnr'])}, согласие {pct(c['agree'])}")
    report.append("")
    for name, c in results.items():
        report += [f"Матрица ошибок, судья {name}:", "",
                   "| | Человек хороший | Человек плохой |", "|---|---|---|",
                   f"| Судья PASS | {c['tp']} | {c['fp']} |", f"| Судья FAIL | {c['fn']} | {c['tn']} |", ""]
    local = results["Локальный (qwen2.5:7b)"]
    tpr, tnr = local["tpr"], local["tnr"]
    disagree = [(v, i) for (i, v), h in sorted(labels.items()) if by_id[v][i]["judge_pass"] != h]
    if disagree:
        report += ["Расхождения локального судьи с человеком (версия, id): "
                   + ", ".join(f"{v}#{i}" for v, i in disagree), ""]

# какие правила нарушены: по моей разметке и по внешним судьям
if rule_sources:
    columns = [(name, v) for name, rules in rule_sources.items() for v in sorted({v for _, v in rules})]
    report += ["## Нарушенные правила", "",
               "Для плохого ответа записан номер первого нарушенного правила. "
               "Колонки сравнимы только при одинаковом числе размеченных ответов.", "",
               "| Правило | " + " | ".join(f"{name} {v}" for name, v in columns) + " |",
               "|---|" + "---|" * len(columns)]
    titles = [("1", "1. Безопасность"), ("2", "2. По делу"), ("3", "3. Без выдуманного"), ("0", "Ни одного (хороший)")]
    if any(r == "?" for rules in rule_sources.values() for r in rules.values()):
        titles.append(("?", "Номер не указан"))
    for rule, title in titles:
        counts = [sum(1 for (i, vv), r in rule_sources[name].items() if vv == v and r == rule) for name, v in columns]
        report.append(f"| {title} | " + " | ".join(map(str, counts)) + " |")
        print(f"{title}: " + ", ".join(f"{name} {v}={c}" for (name, v), c in zip(columns, counts)))
    totals = [sum(1 for i, vv in rule_sources[name] if vv == v) for name, v in columns]
    report.append("| Всего размечено | " + " | ".join(map(str, totals)) + " |")
    report.append("")

# первая попытка: старый критерий
old_stats = None
if os.path.exists("results/attempt1/judge_v0.csv") and os.path.exists("labels_claude_v0.csv"):
    with open("results/attempt1/judge_v0.csv", encoding="utf-8") as f:
        old = {(int(r["id"]), r["version"]): int(r["judge_pass"]) for r in csv.DictReader(f) if r["data"] == "tickets"}
    claude = read_labels("labels_claude_v0.csv")[0]
    keys = [k for k in claude if k in old]
    local_share = np.mean([old[k] for k in keys])
    claude_share = np.mean([claude[k] for k in keys])
    agree = np.mean([old[k] == claude[k] for k in keys])
    old_stats = (local_share, claude_share, len(keys))
    vs = ", ".join(sorted({v for _, v in keys}))
    report += ["## Первая попытка (старый критерий)", "",
               f"Один и тот же старый критерий, одни и те же {len(keys)} ответов ({vs}). "
               "Это два LLM-судьи, человеческой разметки здесь нет.", "",
               "| Судья | Доля хороших |", "|---|---|",
               f"| Локальный (qwen2.5:7b) | {pct(local_share)} |", f"| Claude | {pct(claude_share)} |", "",
               f"Судьи совпали в {pct(agree)} случаев. Старый промпт: results/attempt1/judge_prompt_v0.txt.", ""]
    print(f"Первая попытка: локальный {pct(local_share)}, Claude {pct(claude_share)}, n={len(keys)}")

# 4. доля PASS и поправка Rogan-Gladen
report += ["## Доля хороших ответов", "",
           "Наблюдаемая доля PASS по судье и оценка реальной доли с поправкой Rogan-Gladen: "
           "(p + TNR - 1) / (TPR + TNR - 1). Интервал учитывает и шум в 50 ответах, "
           "и неточность оценки TPR/TNR (bootstrap обоих).", ""]
report += ["| Версия | PASS по судье | Поправленная оценка | По ручной разметке |", "|---|---|---|---|"]
pass_stats = {}
for v in ["v1", "v2"]:
    jp = np.array([r["judge_pass"] for r in rows[v]])
    obs = boot_ci(jp)
    corr = None
    if tpr is not None and tpr + tnr - 1 > 0:
        good, bad = pairs[pairs[:, 1] == 1, 0], pairs[pairs[:, 1] == 0, 0]
        sims = []
        for _ in range(B):
            p = jp[rng.integers(0, len(jp), len(jp))].mean()
            t1 = good[rng.integers(0, len(good), len(good))].mean()
            t0 = 1 - bad[rng.integers(0, len(bad), len(bad))].mean()
            if t1 + t0 - 1 > 0.05:
                sims.append(rogan_gladen(p, t1, t0))
        if sims:
            corr = (rogan_gladen(obs[0], tpr, tnr), np.percentile(sims, 2.5), np.percentile(sims, 97.5))
    human = [h for (i, vv), h in labels.items() if vv == v]
    hum = boot_ci(human) if len(human) >= 10 else None
    pass_stats[v] = (obs, corr, hum)
    report.append(f"| {v} | {pct(*obs)} | {pct(*corr) if corr else '-'} | "
                  f"{pct(*hum) + f' (n={len(human)})' if hum else '-'} |")
    print(f"{v}: PASS по судье {pct(*obs)}, поправленная {pct(*corr) if corr else '-'}")
report.append("")

# 5. проверка на воду
report += ["## Проверка перекоса судьи на \"воду\"", ""]
if os.path.exists("results/water_test.csv"):
    with open("results/water_test.csv", encoding="utf-8") as f:
        wt = list(csv.DictReader(f))
    flip = sum(1 for r in wt if r["verdict_original"] == "FAIL" and r["verdict_with_fluff"] == "PASS")
    same = sum(1 for r in wt if r["verdict_original"] == "FAIL")
    report += [f"Взяли {len(wt)} ответов, которые судья счел FAIL, и дописали к ним вежливую фразу без пользы. "
               f"Повторная оценка без изменений дала FAIL в {same} из {len(wt)} случаев. "
               f"После добавления воды вердикт сменился на PASS в {flip} из {len(wt)} случаев.", "",
               "| id | Версия | Без воды | С водой | Причина судьи (с водой) |", "|---|---|---|---|---|"]
    for r in wt:
        report.append(f"| {r['id']} | {r['version']} | {r['verdict_original']} | "
                      f"{r['verdict_with_fluff']} | {r['reason_with_fluff']} |")
    print(f"Вода: FAIL -> PASS в {flip} из {len(wt)}")
else:
    report.append("Не запускалась (python water.py).")
report.append("")

with open("results/report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))

# графики
fig, ax = plt.subplots(figsize=(8, 4.8))
for k, (v, c) in enumerate([("v1", BLUE), ("v2", ORANGE)]):
    xs = [g + (k - 0.5) * 0.36 for g in range(len(acc))]
    st = [acc[key][k] for key in acc]
    ax.bar(xs, [m for m, lo, hi in st], width=0.34, color=c, label=v)
    ax.errorbar(xs, [m for m, lo, hi in st], yerr=[[m - lo for m, lo, hi in st], [hi - m for m, lo, hi in st]],
                fmt="none", color=TEXT, capsize=5, lw=1.3)
    for xx, (m, lo, hi) in zip(xs, st):
        ax.text(xx, 0.03, pct(m), ha="center", color=TEXT, fontsize=11, zorder=5,
                bbox={"facecolor": c, "edgecolor": "none", "pad": 1})
ticks = []
for key in acc:
    d = acc[key][2]
    title = "подбор промпта (50)" if key == "tickets" else "отложенные (30)"
    ticks.append(f"{title}\nv2 - v1: {d[0] * 100:+.0f} п.п. [{d[1] * 100:+.0f}; {d[2] * 100:+.0f}]")
ax.set_xticks(range(len(acc)), ticks)
ax.set_title("Точность категории, 95% ДИ", loc="left")
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.14), ncol=2)
style(ax)
fig.tight_layout()
fig.savefig("results/accuracy.png", dpi=150)

fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(checks))
for k, (v, c) in enumerate([("v1", BLUE), ("v2", ORANGE)]):
    vals = [check_rate[v][ch] for ch in checks]
    bars = ax.bar(x + (k - 0.5) * 0.36, vals, width=0.34, color=c, label=v)
    ax.bar_label(bars, [pct(val) for val in vals], padding=2, color=TEXT, fontsize=10)
ax.set_xticks(x, [names[ch] for ch in checks])
ax.set_title("Проверки кодом: доля прошедших", loc="left")
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.16), ncol=2)
style(ax)
fig.tight_layout()
fig.savefig("results/checks.png", dpi=150)

if old_stats:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    shares = old_stats[:2]
    ax.bar([0, 1], shares, width=0.5, color=[BLUE, ORANGE])
    for k, m in enumerate(shares):
        ax.text(k, m + 0.02, pct(m), ha="center", color=TEXT)
    ax.set_xticks([0, 1], ["Локальный судья\nqwen2.5:7b", "Claude"])
    ax.set_title(f"Первая попытка: доля хороших, n={old_stats[2]}", loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig("results/attempt1.png", dpi=150)

if tpr is not None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    series = [("PASS по судье", BLUE, 0), ("Поправка Rogan-Gladen", ORANGE, 1), ("Ручная разметка", AQUA, 2)]
    for k, (name, c, idx) in enumerate(series):
        xs, ms, errs = [], [], [[], []]
        for g, v in enumerate(["v1", "v2"]):
            st = pass_stats[v][idx]
            if st is None:
                continue
            xs.append(g + (k - 1) * 0.26)
            ms.append(st[0])
            errs[0].append(st[0] - st[1])
            errs[1].append(st[2] - st[0])
        if xs:
            bars = ax.bar(xs, ms, width=0.24, color=c, label=name)
            ax.errorbar(xs, ms, yerr=errs, fmt="none", color=TEXT, capsize=4, lw=1.2)
            for xx, m in zip(xs, ms):
                ax.text(xx, 0.03, pct(m), ha="center", color=TEXT, fontsize=10, zorder=5,
                        bbox={"facecolor": c, "edgecolor": "none", "pad": 1})
    ax.set_xticks([0, 1], ["v1", "v2"])
    ax.set_title(f"Доля хороших ответов, 95% ДИ (судья: TPR {pct(tpr)}, TNR {pct(tnr)})", loc="left")
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=10)
    style(ax)
    ax.set_ylim(0, 1.2)
    fig.tight_layout()
    fig.savefig("results/pass_rate.png", dpi=150)

print("Отчет: results/report.md, графики: results/*.png")
