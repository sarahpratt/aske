"""Parsing/extraction helpers for model output text.

Shared across the env (`env_response`), the reward (`calibration_reward`), and
the tracker (`tracking.build_turns`). Kept separate from those modules so they
can all import these without a cycle — `extract_boundary_summary`, for example,
is used live by the questioner during probing, not just for the viewer JSON.
"""

import re


# Hard cap on the question text the boundary models / cross-check solver / embedder see.
# 200 words (~1500 chars) covers >99% of well-posed math questions and prevents
# the questioner from hiding nonsense after the question to inflate diversity-
# bonus embedding novelty.
MAX_QUESTION_WORDS = 200


def truncate_question(text: str, max_words: int = MAX_QUESTION_WORDS) -> str:
    if not text:
        return text
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def merge_reasoning_into_content(msg) -> str:
    """Merge a message's separate `reasoning_content` channel (gpt-oss /
    DeepSeek / Qwen-thinking style, emitted in a separate channel by the model
    server) into its `content`, in place, and return the merged text.

    The reasoning trace is prepended so `parse_question` can find #Question# and
    subsequent turns include it. No-op for models that don't emit reasoning.
    """
    content = getattr(msg, "content", None) or ""
    reasoning = getattr(msg, "reasoning_content", None) or ""
    if reasoning:
        content = reasoning + "\n\n" + content
        msg.content = content
    return content


def parse_question(content: str) -> str:
    """Pull the question from after the last #Question# tag, truncated.

    Returns "" if there is no #Question# tag.
    """
    if "#Question#" in content:
        return truncate_question(content.rsplit("#Question#", 1)[1].strip())
    return ""


def parse_math_verdict(text: str) -> bool | None:
    """Parse a yes/no math-classifier response.

    Returns True (math), False (not math), or None (unparseable). Mirrors the
    parser in evals/classify_questions.py: prefer the leading token, then fall
    back to a word-boundary search anywhere in the (possibly chatty) response.
    """
    t = (text or "").strip().lower().lstrip("*_`\"' \t\n")
    if t.startswith("yes"):
        return True
    if t.startswith("no"):
        return False
    if re.search(r"\byes\b", t):
        return True
    if re.search(r"\bno\b", t):
        return False
    return None


def extract_boxed(text: str) -> str | None:
    """Extract the last `\\boxed{...}` from text using depth-counting braces."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx
    depth = 0
    i = idx + len("\\boxed")
    while i < len(text):
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
        i += 1
    return text[start:]  # unclosed — return what we have


def extract_boundary_summary(
    full_response: str, finished: bool, max_summary_chars: int = 2000
) -> str:
    """Build the concise summary of a boundary model's response that the
    questioner sees during probing.

    Priority:
      1. Everything after the last #Summary# / #Output# tag (truncated, but the
         \\boxed{} answer is always preserved).
      2. The \\boxed{} answer alone.
      3. A note that the model didn't produce a structured answer.
    """
    summary_matches = list(re.finditer(
        r'\b(?:summary|output)\b', full_response, re.IGNORECASE,
    ))
    if summary_matches:
        last_match = summary_matches[-1]
        content_start = last_match.end()
        while content_start < len(full_response) and full_response[content_start] in "#*: \t\n\r,.-":
            content_start += 1
        summary = full_response[content_start:].strip()

        # If the post-tag summary doesn't contain a \boxed{} answer but the
        # pre-tag content does, the model put the answer above the Summary
        # section. Prepend it so the questioner still sees the final answer.
        if not extract_boxed(summary):
            pre_tag = full_response[:last_match.start()]
            boxed_pre = extract_boxed(pre_tag)
            if boxed_pre:
                summary = f"{boxed_pre}\n{summary}"

        if len(summary) > max_summary_chars:
            boxed = extract_boxed(summary)
            summary = summary[:max_summary_chars]
            if boxed and boxed not in summary:
                summary = boxed + "\n" + summary
            summary += "\n[Summary truncated]"
        if not finished:
            summary += "\n[Model ran out of tokens]"
        return summary

    boxed = extract_boxed(full_response)
    if boxed:
        return boxed

    if not finished:
        return "[Model ran out of tokens before providing an answer and should be considered incorrect]"
    return "[Model did not provide a structured answer and should be considered incorrect]"
