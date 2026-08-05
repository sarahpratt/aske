#!/usr/bin/env python3
"""Probe a questioner model: generate N questions and classify each as math /
not_math. Works on the base model OR a trained checkpoint / broadcast dir.

Generation runs locally via vLLM (the model under test). Classification runs
via a separate judge endpoint (default: a local solver endpoint) so a collapsed
model doesn't grade its own riddles as math.

Usage:
    python probe_math_questions.py --model /path/to/model_or_broadcast_step --n 50

    # base model:
    python probe_math_questions.py \
        --model models/qwen3_5/Qwen3_5-4B --n 50

    # trained broadcast step (auto-detects base for config/tokenizer):
    python probe_math_questions.py \
        --model outputs/<run>/run_default/broadcasts/step_192 --n 50

    # use a different judge endpoint:
    python probe_math_questions.py --model ... --n 50 \
        --judge-base-url http://localhost:19006/v1 \
        --judge-model-id models/qwen3_5/Qwen3_5-4B
"""

import argparse
import asyncio
import re
import sys
from pathlib import Path

from vllm import LLM, SamplingParams
from openai import AsyncOpenAI

# Reuse the questioner prompts + checkpoint-prep used elsewhere.
sys.path.insert(0, str(Path(__file__).parent.parent / "environments" / "aske" / "aske"))
from prompts import get_questioner_system_prompt, get_first_turn_prompt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from eval_math import prepare_checkpoint_dir  # noqa: E402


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


def resolve_model(model_path: str) -> str:
    """If model_path is a broadcast/ckpt dir w/o config.json, merge with the
    run's base model (same logic as eval_math.py auto-promote)."""
    mp = Path(model_path)
    if mp.is_dir() and not (mp / "config.json").exists():
        run_dir = next((a for a in mp.parents if (a / "configs" / "trainer.toml").exists()), None)
        if run_dir is None:
            sys.exit(f"{model_path} has no config.json and no run configs/trainer.toml ancestor.")
        try:
            import tomllib
        except ModuleNotFoundError:
            import tomli as tomllib
        cfg = tomllib.loads((run_dir / "configs" / "trainer.toml").read_text())
        base = cfg.get("model", {}).get("name")
        print(f"Auto-detected base model: {base}")
        return prepare_checkpoint_dir(model_path, base)
    return model_path


def parse_question(text: str) -> str | None:
    if "#Question#" not in text:
        return None
    q = text.rsplit("#Question#", 1)[1].strip()
    return " ".join(q.split()[:200]) if q else None


def parse_verdict(text: str) -> str | None:
    m = re.search(r"\\boxed\{(math|not_math)\}", text)
    return m.group(1) if m else None


async def classify_all(questions, base_url, model_id, concurrency):
    client = AsyncOpenAI(base_url=base_url, api_key="EMPTY")
    sem = asyncio.Semaphore(concurrency)

    async def one(q):
        async with sem:
            try:
                r = await client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": CLASSIFY_PROMPT.format(question=q)}],
                    temperature=0.0,
                    max_tokens=200,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                return parse_verdict(r.choices[0].message.content or "")
            except Exception as e:
                print(f"  judge error: {e}", file=sys.stderr)
                return None

    return await asyncio.gather(*[one(q) for q in questions])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model path / broadcast step dir")
    ap.add_argument("--n", type=int, default=50, help="number of questions to generate")
    ap.add_argument("--num-probing", type=int, default=3, help="num_probing for the system prompt")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--judge-base-url", default="http://localhost:19006/v1")
    ap.add_argument("--judge-model-id", default="models/qwen3_5/Qwen3_5-4B")
    ap.add_argument("--judge-concurrency", type=int, default=8)
    args = ap.parse_args()

    model_path = resolve_model(args.model)

    # --- generate questions ---
    system_prompt = get_questioner_system_prompt(args.num_probing, "math")
    first_turn = get_first_turn_prompt(args.num_probing)
    llm = LLM(model=model_path, gpu_memory_utilization=args.gpu_memory_utilization, trust_remote_code=True)
    tok = llm.get_tokenizer()
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": first_turn}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=0.95, top_k=20, max_tokens=args.max_tokens)
    out = llm.generate([prompt], sp)[0]
    raw = [o.text for o in out.outputs]
    questions = [q for q in (parse_question(t) for t in raw) if q]
    print(f"\nGenerated {len(raw)} completions, parsed {len(questions)} questions with #Question# tag.\n")

    # --- classify ---
    verdicts = asyncio.run(classify_all(questions, args.judge_base_url, args.judge_model_id, args.judge_concurrency))

    n_math = sum(v == "math" for v in verdicts)
    n_not = sum(v == "not_math" for v in verdicts)
    n_unp = sum(v is None for v in verdicts)
    n_noparse = len(raw) - len(questions)

    print("=" * 70)
    print(f"MODEL: {args.model}")
    print(f"  generated:        {len(raw)}")
    print(f"  no #Question#:    {n_noparse}")
    print(f"  classified math:  {n_math}")
    print(f"  classified NOT:   {n_not}")
    print(f"  judge unparsed:   {n_unp}")
    if questions:
        print(f"  math rate (of parsed): {n_math / len(questions):.1%}")
    print("=" * 70)
    for q, v in zip(questions, verdicts):
        tag = {"math": "  MATH", "not_math": "X NOT ", None: "? ??? "}[v]
        print(f"  [{tag}] {q[:130]}")


if __name__ == "__main__":
    main()
