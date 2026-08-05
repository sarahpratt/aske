"""Prompts for the question generation environment."""

# Probing prompts: boundary models output #Summary# + boxed answer + brief summary.
# Only the part after #Summary# is shown to the questioner (keeps context short).
BOUNDARY_SYSTEM_PROMPT_PROBE = (
    "Answer the given question. Work through the problem, keeping your reasoning concise. "
    "When you are done, output #Summary# followed by your final answer in \\boxed{} "
    "and a summary (3-10 sentences) of how you arrived at it."
)

BOUNDARY_QUESTION_SUFFIX_PROBE = (
    "\n\nWhen you are done, output #Summary# followed by your final answer in \\boxed{} "
    "and a summary (3-10 sentences) of your approach."
)

# Grading prompts: used by the reward function and cross-check solver. No #Summary# needed —
# the reward function just extracts \boxed{} from the raw response.
BOUNDARY_SYSTEM_PROMPT_GRADE = (
    "Answer the given question. Think step-by-step but keep your reasoning concise. "
    "Output the final solution in \\boxed{}."
)

BOUNDARY_QUESTION_SUFFIX_GRADE = "\n\nOutput the final solution in \\boxed{}."

BOUNDARY_SYSTEM_PROMPT = BOUNDARY_SYSTEM_PROMPT_PROBE
BOUNDARY_QUESTION_SUFFIX = BOUNDARY_QUESTION_SUFFIX_PROBE


# Math-question classifier: optionally used by the reward function to reject
# degenerate final questions (a known instability failure mode) before grading.
# The judge model answers yes/no; "no" -> the rollout is treated like too_hard.
CLASSIFY_MATH_SYSTEM_PROMPT = (
    "You are a strict classifier. You decide whether a given text is a math "
    "question written in english. It needs to both be a math question and written in english to qualify. "
    "Respond with a single word: yes or no. Do NOT attempt to answer "
    "or solve the question itself."
)


def get_classify_math_prompt(question: str) -> str:
    return (
        f"Question:\n\\[{question}\\]\n\n"
        f"Is the above question a math question? Output only yes or no. Do not "
        f"answer the question. Just output whether it is a math question or not."
    )


def get_questioner_system_prompt(num_probing: int, topic: str) -> str:
    return (
        f"TASK: Find a {topic} question that exactly one of two models can solve correctly.\n\n"

        f"CONSTRAINTS:\n"
        f"- The question must have a single unambiguous answer expressible in \\boxed{{}} format "
        f"(integer, fraction, decimal, or short expression).\n"
        f"- Answering models see ONLY the current question. They have no memory of prior rounds.\n"
        f"- The end goal is a question that only one model gets correct — both right or both wrong does not count.\n\n"

        f"STRATEGY:\n"
        f"You have {num_probing} probing rounds before you must output a final question.  Only the final round question "
        f"matters for success. The probing rounds should be used to gather information about the models' differing abilities. \n\n"

        f"RESPONSE FORMAT (every turn, probing and final):\n\n"

        f"#Reasoning#\n"
        f"Reason through the previous round (if any) and decide what to target next. "
        f"This is your private scratchpad — NOT sent to the models. Each round, consider:\n"
        f"- What concepts or difficulty levels seem to separate the two models\n"
        f"- What kinds of questions could effectively target that gap\n\n"

        f"#Draft#\n"
        f"Propose a candidate question and work through its solution end-to-end. If the answer "
        f"is ambiguous, has multiple valid values, or depends on unstated assumptions, draft "
        f"another and try again. End with \\boxed{{answer}}. This section is NOT sent to the "
        f"answering models.\n\n"

        f"#Question#\n"
        f"Your final question, copied cleanly from the draft. Everything after the #Question# "
        f"tag is sent verbatim to both models, so stop generating once you've finished writing "
        f"the question itself — do not include solutions, reasoning, hints, or any other text "
        f"after the question.\n\n"

        f"Output exactly one #Reasoning# section, one #Draft# section, and one #Question# "
        f"section per turn, in that order."
    )


def get_first_turn_prompt(num_probing) -> str:
    return (
        f"This is your first probing round out of {num_probing}. Decide on your first question. You will receive the responses of each model to this question which can be used to gauge their abilities for future rounds.\n\n"
        f"Use #Reasoning# to plan your approach."
        f"Use #Draft# to propose a candidate question and work through its solution. "
        f"Then commit to probing question number 1 under #Question#.\n\n"
        f"Be concise.\n\n"
    )


def get_probing_feedback_prompt(
    boundary_a_answer: str,
    boundary_b_answer: str,
    next_question_num: int,
) -> str:
    return (
        f"Responses to probing round {next_question_num-1}:\n"
        f"Model 1 answered:\n[{boundary_a_answer}]\n\n"
        f"Model 2 answered:\n[{boundary_b_answer}]\n\n"
        f"Use #Reasoning# to process these results: assess who got it right, what that reveals "
        f"about each model's capabilities, and consider what to target next. "
        f"Use #Draft# to propose a candidate question and work through its solution. "
        f"Then commit to probing question number {next_question_num} under #Question#.\n\n"
        f"Be concise.\n\n"
    )


def get_no_question_feedback_prompt(
    next_question_num: int,
    num_probing: int,
    truncated: bool = True,
) -> str:
    if truncated:
        reason = (
            "No question was found in your previous response — "
            "you ran out of tokens before producing a #Question# tag, "
            "and thus the models had no question to answer. "
            "Keep your reasoning shorter this time."
        )
    else:
        reason = (
            "No question was found in your previous response — "
            "you did not use the #Question# tag, "
            "and thus the models had no question to answer. "
            "You must output your question under the #Question# tag exactly as shown below."
        )
    return (
        f"{reason}\n\n"
        f"Ask probing question number {next_question_num} of {num_probing} under #Question#.\n\n"
         f"Use #Reasoning# to process these results: assess who got it right, what that reveals "
        f"about each model's capabilities, and consider what to target next. "
        f"Use #Draft# to propose a candidate question and work through its solution. "
        f"Then commit to probing question number {next_question_num} under #Question#.\n\n"
        f"Be concise.\n\n"
    )


def get_final_question_prompt(
    boundary_a_answer: str,
    boundary_b_answer: str,
    num_probing
) -> str:
    return (
        f"Responses to probing round {num_probing}:\n"
        f"Model 1 answered:\n[{boundary_a_answer}]\n\n"
        f"Model 2 answered:\n[{boundary_b_answer}]\n\n"
        f"This was your last probing round. You must now produce the final discriminating question. Use #Reasoning# to:\n"
        f"- Synthesize what you have learned about each model's strengths and weaknesses\n"
        f"- Identify the specific gap your final question should exploit\n"
        f"- Brainstorm several candidate final questions and work through their solutions\n"
        f"- Pick the candidate most likely to be solved by exactly one model\n"
        f"You may reuse a probing question if you believe it discriminates well. "
        f"Use #Draft# to propose your final question and work through its solution. "
        f"Then commit to your final question under #Question#.\n\n"
        f"Be concise.\n\n"
    )


def get_no_question_final_question_prompt(truncated: bool = True) -> str:
    if truncated:
        reason = (
            "No question was found in your previous response — "
            "you ran out of tokens before producing a #Question# tag. "
            "Keep your reasoning much shorter this time."
        )
    else:
        reason = (
            "No question was found in your previous response — "
            "you did not use the #Question# tag. "
            "You must output your question under the #Question# tag exactly as shown below."
        )
    return (
        f"{reason}\n\n"
        f"This was your last probing round. You must now produce the final discriminating question. Use #Reasoning# to:\n"
        f"- Synthesize what you have learned about each model's strengths and weaknesses\n"
        f"- Identify the specific gap your final question should exploit\n"
        f"- Brainstorm several candidate final questions and work through their solutions\n"
        f"- Pick the candidate most likely to be solved by exactly one model\n"
        f"You may reuse a probing question if you believe it discriminates well. "
        f"Use #Draft# to propose your final question and work through its solution. "
        f"Then commit to your final question under #Question#.\n\n"
    )
