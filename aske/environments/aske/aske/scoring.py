"""Pure scoring helpers for the ASKE v1 task, decoupled from any framework state.

These are lifted from the v0 `rewards.py` and stripped of the `state`-dict /
tracker plumbing (the v1 `Task` calls them with values pulled off the `Trace`,
and metrics go straight to `trace.record_metric`). The grading logic itself is
unchanged.
"""

import asyncio
import logging
import re
from typing import List, Optional, Tuple

from .clients import EmbeddingClient, ModelClient
from .math_parser import are_equivalent, extract_answer_from_response, grade_mc_answer
from .parsing import parse_math_verdict
from .prompts import (
    BOUNDARY_QUESTION_SUFFIX_GRADE,
    BOUNDARY_SYSTEM_PROMPT_GRADE,
    CLASSIFY_MATH_SYSTEM_PROMPT,
    get_classify_math_prompt,
)

logger = logging.getLogger("aske.scoring")


# --------------------------------------------------------------------------- #
# Answer grading (verbatim from v0 rewards.py)
# --------------------------------------------------------------------------- #
async def is_math_question(
    cross_check_solver: ModelClient, question: str, max_tokens: int
) -> Tuple[Optional[bool], str]:
    """Ask the cross-check solver whether `question` is a math problem.

    Returns (verdict, raw_text); verdict is None when unparseable (callers treat
    None as "math" and grade normally rather than punish on math-classifier noise).
    """
    response = await cross_check_solver.query(
        question=get_classify_math_prompt(question),
        system_prompt=CLASSIFY_MATH_SYSTEM_PROMPT,
        max_tokens=max_tokens,
        temperature=0.0,
        is_final=False,
    )
    return parse_math_verdict(response.text), response.text


def grade_answer(extracted, cross_check_answer, question, label: str = "") -> bool:
    """Is `extracted` correct against `cross_check_answer` for `question`? MC by
    canonical label, else numeric/symbolic equivalence."""
    if extracted is None or cross_check_answer is None:
        return False
    try:
        mc = grade_mc_answer(extracted, cross_check_answer, question)
        if mc is not None:
            return mc
    except Exception as e:
        logger.error(f"MC grading {label} failed: {e}")
    try:
        return are_equivalent(extracted, cross_check_answer)
    except Exception as e:
        logger.error(f"Comparing {label} answer failed: {e}")
        return False


_EQUIV_CHECK_SYSTEM_PROMPT = (
    "You are a strict grader. You are given a question, an answer key, and a proposed "
    "solution. Decide whether the proposed solution reaches the same final answer as the "
    "answer key. Respond with only 'yes' or 'no'."
)


def _equiv_check_prompt(question: str, answer_key: str, solution: str) -> str:
    return (
        f"Question:\n{question}\n\n"
        f"Answer key:\n{answer_key}\n\n"
        f"Given this question and answer key, does this solution match the answer key? "
        f"Output just yes or no.\n\n"
        f"Solution:\n{solution}"
    )


async def equiv_check_matches_answer_key(
    cross_check_solver: ModelClient, question: str, answer_key: str, solution: str,
    max_tokens: int = 16,
) -> bool:
    """LLM fallback for parsing false-negatives: ask the cross-check model whether
    `solution` matches `answer_key` for `question`. Returns True on a 'yes' verdict; on
    a 'no'/unparseable/errored response returns False (conservative — keep the parse)."""
    resp = await cross_check_solver.query(
        question=_equiv_check_prompt(question, answer_key, solution),
        system_prompt=_EQUIV_CHECK_SYSTEM_PROMPT,
        max_tokens=max_tokens, temperature=0.0, is_final=True,
    )
    # Last yes/no word = the verdict (robust to a reasoning preamble on thinking models).
    hits = re.findall(r"\b(yes|no)\b", (resp.text or "").lower())
    return hits[-1] == "yes" if hits else False


async def compute_calibration(
    question: str,
    boundary_a: ModelClient,
    boundary_b: ModelClient,
    cross_check_solver: ModelClient,
    *,
    max_boundary_tokens_final: int = 6000,
    max_cross_check_tokens: int = 10000,
    too_easy_reward: float = 0.0,
    too_hard_penalty: float = 0.0,
    require_math_question: bool = False,
    math_check_max_tokens: int = 32,
    use_llm_equiv_check: bool = True,
    equiv_check_max_tokens: int = 16,
) -> Tuple[float, dict]:
    """Grade the questioner's final `question`. Returns (reward, info).

        calibrated (exactly one boundary correct)  -> +1.0
        too easy (both correct)                     -> too_easy_reward
        too hard (neither correct)                  -> too_hard_penalty
        not a math question (if require_math)       -> too_hard_penalty
        no question / boundary query error          -> 0.0

    `info` carries the graded outcome for metrics/logging (a_correct, b_correct,
    outcome label, raw texts).
    """
    info: dict = {"question_text": question or "No question found"}

    if not question:
        info["outcome"] = "no_question"
        return 0.0, info

    if require_math_question:
        is_math, verdict = await is_math_question(
            cross_check_solver, question, math_check_max_tokens
        )
        info["math_check_verdict"] = verdict
        info["math_check_is_math"] = is_math
        if is_math is False:
            info["outcome"] = "not_math"
            return too_hard_penalty, info

    graded_question = question + BOUNDARY_QUESTION_SUFFIX_GRADE
    final_a, final_b = await asyncio.gather(
        boundary_a.query(
            question=graded_question, system_prompt=BOUNDARY_SYSTEM_PROMPT_GRADE,
            max_tokens=max_boundary_tokens_final, is_final=True,
        ),
        boundary_b.query(
            question=graded_question, system_prompt=BOUNDARY_SYSTEM_PROMPT_GRADE,
            max_tokens=max_boundary_tokens_final, is_final=True,
        ),
    )
    if final_a.text == "PROCESSING_ERROR" or final_b.text == "PROCESSING_ERROR":
        info.update(outcome="boundary_error", final_a=final_a, final_b=final_b)
        return 0.0, info

    cross_check_answer = await cross_check_solver.query(
        question=graded_question, system_prompt=BOUNDARY_SYSTEM_PROMPT_GRADE,
        max_tokens=max_cross_check_tokens, is_final=True,
    )
    ext_a = extract_answer_from_response(final_a.text)
    ext_b = extract_answer_from_response(final_b.text)
    ext_cross_check = extract_answer_from_response(cross_check_answer.text)
    a_correct = grade_answer(ext_a, ext_cross_check, question, "boundary_a")
    b_correct = grade_answer(ext_b, ext_cross_check, question, "boundary_b")

    # LLM equiv check: catches equivalence false-negatives — the parsed answers the
    # symbolic checker (are_equivalent) couldn't match but that are actually the same
    # (e.g. 0.5 vs 1/2, different valid forms). Compares the PARSED/boxed answers only
    # (ext_*), so the call is tiny — no full-solution prefill. For any boundary graded
    # INCORRECT (with an extracted answer), a "yes" promotes it; never demotes.
    a_equiv_check = b_equiv_check = None
    if use_llm_equiv_check and ext_cross_check is not None and not (a_correct and b_correct):
        keys, tasks = [], []
        if not a_correct and ext_a is not None:
            keys.append("a"); tasks.append(equiv_check_matches_answer_key(
                cross_check_solver, question, ext_cross_check, ext_a, equiv_check_max_tokens))
        if not b_correct and ext_b is not None:
            keys.append("b"); tasks.append(equiv_check_matches_answer_key(
                cross_check_solver, question, ext_cross_check, ext_b, equiv_check_max_tokens))
        if tasks:
            verdicts = dict(zip(keys, await asyncio.gather(*tasks)))
            a_equiv_check, b_equiv_check = verdicts.get("a"), verdicts.get("b")
            if a_equiv_check:
                a_correct = True
            if b_equiv_check:
                b_correct = True

    if a_correct != b_correct:
        reward = 1.0
        outcome = "calibrated"
    elif a_correct and b_correct:
        reward = too_easy_reward
        outcome = "too_easy"
    else:
        reward = too_hard_penalty
        outcome = "too_hard"

    info.update(
        outcome=outcome, a_correct=a_correct, b_correct=b_correct,
        # Equiv-check verdicts: None if not run (parsing already correct), else the
        # bool. `equiv_check_promoted` = the equiv_check flipped a parsing-incorrect to correct.
        a_equiv_check=a_equiv_check, b_equiv_check=b_equiv_check,
        equiv_check_promoted=bool(a_equiv_check) or bool(b_equiv_check),
        # Response objects (not just text) so the tracker can read .finished / .usage.
        final_a=final_a, final_b=final_b, cross_check_answer=cross_check_answer,
        extracted=(ext_a, ext_b, ext_cross_check),
    )
    return reward, info


# --------------------------------------------------------------------------- #
# Format penalty (adapted to take assistant message contents directly)
# --------------------------------------------------------------------------- #
def format_penalty(assistant_contents: List[str], penalty: float) -> float:
    """Per-turn format cost: each assistant turn must contain exactly one
    #Reasoning#, one #Draft#, and one #Question# tag; deviations cost `penalty`
    each, summed across turns."""
    if penalty == 0.0:
        return 0.0
    n_bad = sum(
        1
        for c in assistant_contents
        if c.count("#Reasoning#") != 1
        or c.count("#Draft#") != 1
        or c.count("#Question#") != 1
    )
    return penalty * n_bad


# --------------------------------------------------------------------------- #
# Diversity bonus: sliding global buffer of question embeddings.
#
# The buffer is process-global (one per env-server pool worker), matching v0's
# per-process buffer. Gated by the calibration reward so only good questions earn
# a bonus.
# --------------------------------------------------------------------------- #
_DIVERSITY_BUFFER: list = []
_DIVERSITY_LOCK: Optional[asyncio.Lock] = None


def _diversity_lock() -> asyncio.Lock:
    global _DIVERSITY_LOCK
    if _DIVERSITY_LOCK is None:
        _DIVERSITY_LOCK = asyncio.Lock()
    return _DIVERSITY_LOCK


async def compute_diversity_bonus(
    embedding_client: EmbeddingClient,
    questions: List[str],
    *,
    alpha: float,
    buffer_size: int,
    top_k: int,
    calibration_reward: float,
) -> Tuple[float, float]:
    """Novelty bonus vs the sliding buffer, gated by the (non-negative) calibration
    reward. Returns (bonus, mean_top_k_similarity)."""
    import numpy as np

    questions = [q for q in questions if q and q != "No question found"]
    if not questions:
        return 0.0, 0.0

    embs = await asyncio.gather(*[embedding_client.encode(q) for q in questions])
    valid = [e for e in embs if e is not None]
    if not valid:
        return 0.0, 0.0
    emb_mat = np.asarray(valid, dtype=np.float32)
    emb_unit = emb_mat / (np.linalg.norm(emb_mat, axis=1, keepdims=True) + 1e-8)

    async with _diversity_lock():
        if len(_DIVERSITY_BUFFER) == 0:
            raw_bonus = 0.5 * alpha
            mean_top_k_sim = 0.0
        else:
            buf = np.asarray(_DIVERSITY_BUFFER, dtype=np.float32)
            buf_unit = buf / (np.linalg.norm(buf, axis=1, keepdims=True) + 1e-8)
            sims = emb_unit @ buf_unit.T
            k = min(top_k, sims.shape[1])
            mean_top_k_sim = float(np.partition(sims, -k, axis=1)[:, -k:].mean())
            raw_bonus = alpha * (1.0 - mean_top_k_sim)
        _DIVERSITY_BUFFER.extend(emb_mat.tolist())
        if len(_DIVERSITY_BUFFER) > buffer_size:
            del _DIVERSITY_BUFFER[: len(_DIVERSITY_BUFFER) - buffer_size]

    bonus = raw_bonus * max(0.0, calibration_reward)
    return bonus, mean_top_k_sim
