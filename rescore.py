# перескоривает сохраненные ответы текущим судьей, ответы модели заново не генерирует
import json

from inspect_ai import score
from inspect_ai.log import write_eval_log

from bank_eval import category_match, code_checks, judge
from logs_util import LOG_DIRS, ROOT, SOURCE_DIRS, find_log

JUDGE = "ollama/qwen2.5:7b"

for data in ["tickets", "holdout"]:
    with open(ROOT / "data" / f"{data}.jsonl", encoding="utf-8") as f:
        targets = {t["id"]: t["category"] for t in map(json.loads, f)}
    LOG_DIRS[data].mkdir(parents=True, exist_ok=True)
    for prompt in ["v1", "v2"]:
        log = find_log(prompt, data, SOURCE_DIRS)
        for s in log.samples:
            s.target = targets[int(s.id)]
        new = score(log, [code_checks(), category_match(), judge(JUDGE)], action="overwrite", display="none")
        name = str(log.location).split("/")[-1]
        write_eval_log(new, str(LOG_DIRS[data] / name))
        same = all(a.output.completion == b.output.completion for a, b in zip(log.samples, new.samples))
        passed = sum(s.scores["judge"].value == "C" for s in new.samples)
        unparsed = sum(not s.scores["judge"].metadata["parsed"] for s in new.samples)
        no_rule = sum(s.scores["judge"].metadata["rule"] == "?" for s in new.samples)
        print(f"{data} {prompt}: PASS {passed} из {len(new.samples)}, не разобрано {unparsed}, "
              f"FAIL без номера правила {no_rule}, ответы те же: {same}")
