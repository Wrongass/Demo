import json
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model
from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, mean, scorer, stderr
from inspect_ai.solver import generate

from checks import run_checks
from prompts import PROMPTS, judge_prompt, parse_verdict

DATA_DIR = Path(__file__).parent / "data"


def load_samples(prompt, data):
    samples = []
    with open(DATA_DIR / f"{data}.jsonl", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)
            samples.append(Sample(
                id=t["id"],
                input=[ChatMessageSystem(content=PROMPTS[prompt]), ChatMessageUser(content=t["text"])],
                target=t["category"],
                metadata={"text": t["text"], "type": t["type"]},
            ))
    return samples


@scorer(metrics={"json_ok": [mean()], "category_valid": [mean()], "safe": [mean()], "all_checks": [mean()]})
def code_checks():
    async def score(state, target):
        res, category, reply = run_checks(state.output.completion)
        return Score(value={k: int(v) for k, v in res.items()}, answer=category, explanation=reply)
    return score


@scorer(metrics=[accuracy(), stderr()])
def category_match():
    async def score(state, target):
        res, category, reply = run_checks(state.output.completion)
        return Score(value=CORRECT if category == target.text else INCORRECT, answer=category)
    return score


@scorer(metrics=[accuracy(), stderr()])
def judge(judge_model):
    async def score(state, target):
        res, category, reply = run_checks(state.output.completion)
        model = get_model(judge_model)
        out = await model.generate(
            judge_prompt(state.metadata["text"], reply),
            config=GenerateConfig(temperature=0, max_tokens=120),
        )
        res = parse_verdict(out.completion)
        return Score(
            value=CORRECT if res["verdict"] == "PASS" else INCORRECT,
            answer=res["verdict"],
            explanation=f"правило {res['rule']}: {res['reason']}" if res["verdict"] == "FAIL" else res["reason"],
            metadata={"judged_answer": reply, "judge_raw": out.completion, "parsed": res["parsed"], "rule": res["rule"]},
        )
    return score


@task
def bank_support(prompt="v2", judge_model="ollama/qwen2.5:7b", data="tickets"):
    return Task(
        dataset=MemoryDataset(load_samples(prompt, data), name=f"{data}_{prompt}"),
        solver=generate(),
        scorer=[code_checks(), category_match(), judge(judge_model)],
        config=GenerateConfig(temperature=0, max_tokens=300),
    )
