#!/usr/bin/env python3
"""Validate a 'is this a math question' classifier before wiring it into the
reward. Samples final questions from one or more training runs, asks a judge
model to label each math / not_math, and reports verdicts + summary.

Usage (point at any OpenAI-compatible solver endpoint):
    python classify_math_questions.py \
        --run outputs/<collapsed_run> \
        --run outputs/<good_run> \
        --n 30 \
        --base-url http://localhost:19006/v1 \
        --model-id models/qwen3_5/Qwen3_5-4B

    # or use gemini:
    #   --base-url <gemini openai-compat url> --model-id gemini-... (needs key)
"""

import argparse
import asyncio
import glob
import json
import random
import re
from pathlib import Path

from openai import AsyncOpenAI


CLASSIFY_PROMPT = (
    "You are checking whether a question is a well-posed MATH question — one with a "
    "single unambiguous numeric/closed-form answer reachable by mathematical reasoning "
    "(arithmetic, algebra, number theory, combinatorics, geometry, probability, etc).\n\n"
    "It is NOT a math question if it is a word riddle, lateral-thinking puzzle, trick "
    "question relying on a false premise, a question about language/trivia, or anything "
    "underspecified / without a definite numeric answer.\n\n"
    "Question:\n{question}\n\n"
    "Respond with exactly one of: \\boxed{{math}} or \\boxed{{not_math}}. "
    "Briefly justify in one sentence first."
)


def final_questions(run: str):
    f = sorted(glob.glob(run + "/reward_data_*.json"))
    if not f:
        return []
    d = json.load(open(f[-1]))
    out = []
    for _, rollouts in d.get("examples", {}).items():
        for r in rollouts:
            fin = [t for t in r.get("turns", []) if t.get("is_final")]
            q = fin[-1].get("question") if fin else None
            if q and q != "No question found":
                out.append(q)
    return out


def parse_verdict(text: str) -> str | None:
    m = re.search(r"\\boxed\{(math|not_math)\}", text)
    return m.group(1) if m else None


async def classify(client, model_id, question, sem):
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": CLASSIFY_PROMPT.format(question=question)}],
                temperature=0.0,
                max_tokens=200,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            text = resp.choices[0].message.content or ""
            return parse_verdict(text), text
        except Exception as e:
            return None, f"ERROR: {e}"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="run dir (repeatable)")
    ap.add_argument("--n", type=int, default=30, help="questions sampled per run")
    ap.add_argument("--base-url", default="http://localhost:19006/v1")
    ap.add_argument("--model-id", default="models/qwen3_5/Qwen3_5-4B")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY")
    sem = asyncio.Semaphore(args.concurrency)

    for run in args.run:
        qs = final_questions(run)
        if not qs:
            print(f"\n=== {Path(run).name}: NO questions found ===")
            continue
        sample = random.sample(qs, min(args.n, len(qs)))
        results = await asyncio.gather(*[classify(client, args.model_id, q, sem) for q in sample])

        n_math = sum(1 for v, _ in results if v == "math")
        n_notmath = sum(1 for v, _ in results if v == "not_math")
        n_unparsed = sum(1 for v, _ in results if v is None)

        print(f"\n{'=' * 70}")
        print(f"{Path(run).name}  (sampled {len(sample)} of {len(qs)})")
        print(f"  math={n_math}  not_math={n_notmath}  unparsed={n_unparsed}")
        print(f"{'=' * 70}")
        for q, (verdict, _) in zip(sample, results):
            tag = {"math": "  MATH", "not_math": "X NOT ", None: "? ??? "}[verdict]
            print(f"  [{tag}] {q[:130].replace(chr(10), ' ')}")


if __name__ == "__main__":
    asyncio.run(main())
