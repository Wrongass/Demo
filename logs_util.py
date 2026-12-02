import csv
import json
from pathlib import Path

from inspect_ai.log import list_eval_logs, read_eval_log

ROOT = Path(__file__).parent
# набор данных -> папка с исходным прогоном (ответы модели и первый судья)
SOURCE_DIRS = {"tickets": ROOT / "logs" / "full", "holdout": ROOT / "logs" / "holdout"}
# набор данных -> те же ответы, перескоренные новым судьей (rescore.py)
LOG_DIRS = {"tickets": ROOT / "logs" / "full_judge2", "holdout": ROOT / "logs" / "holdout_judge2"}


def find_log(prompt, data="tickets", dirs=LOG_DIRS):
    # последний успешный лог полного прогона для нужной версии промпта
    best = None
    log_dir = dirs[data]
    for info in list_eval_logs(str(log_dir)):
        log = read_eval_log(info, header_only=True)
        if log.status != "success" or log.eval.task_args.get("prompt") != prompt:
            continue
        if best is None or log.eval.created > best.eval.created:
            best = log
    if best is None:
        raise SystemExit(f"Нет лога для {prompt} в {log_dir}. Сначала запусти прогон")
    return read_eval_log(best.location)


def load_rows(prompt, data="tickets"):
    log = find_log(prompt, data)
    # эталон берем из файла, чтобы правки разметки не требовали нового прогона модели
    targets = {}
    with open(ROOT / "data" / f"{data}.jsonl", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)
            targets[t["id"]] = t
    rows = []
    for s in log.samples:
        checks = s.scores["code_checks"]
        j = s.scores["judge"]
        t = targets[int(s.id)]
        category = s.scores["category_match"].answer
        rows.append({
            "id": int(s.id),
            "version": prompt,
            "text": s.metadata["text"],
            "type": t["type"],
            "target": t["category"],
            "output": s.output.completion,
            "category": category,
            "cat_correct": int(category == t["category"]),
            "json_ok": checks.value["json_ok"],
            "category_valid": checks.value["category_valid"],
            "safe": checks.value["safe"],
            "all_checks": checks.value["all_checks"],
            "answer": j.metadata["judged_answer"],
            "judge_pass": int(j.value == "C"),
            "judge_reason": j.explanation,
            "judge_rule": j.metadata["rule"],
        })
    rows.sort(key=lambda r: r["id"])
    return rows


def read_labels(path):
    # возвращает два словаря по ключу (id, версия): хороший ли ответ и нарушенное правило
    # label: good или номер нарушенного правила 1/2/3; также PASS/FAIL/bad с колонкой rule, если она есть
    good, rules = {}, {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key = (int(r["id"]), r["version"].strip().lower())
            value = r["label"].strip().lower()
            if value in ("good", "pass"):
                good[key], rules[key] = 1, "0"
            elif value in ("1", "2", "3"):
                good[key], rules[key] = 0, value
            elif value in ("bad", "fail"):
                good[key], rules[key] = 0, (r.get("rule") or "?").strip()
            else:
                raise SystemExit(f"{path}: непонятная метка {r['label']!r} (id={r['id']})")
    return good, rules


def compare(judge, human):
    keys = [k for k in human if k in judge]
    tp = sum(1 for k in keys if judge[k] == 1 and human[k] == 1)
    fp = sum(1 for k in keys if judge[k] == 1 and human[k] == 0)
    fn = sum(1 for k in keys if judge[k] == 0 and human[k] == 1)
    tn = sum(1 for k in keys if judge[k] == 0 and human[k] == 0)
    nan = float("nan")
    return {"n": len(keys), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "tpr": tp / (tp + fn) if tp + fn else nan,
            "tnr": tn / (tn + fp) if tn + fp else nan,
            "agree": (tp + tn) / len(keys) if keys else nan}
