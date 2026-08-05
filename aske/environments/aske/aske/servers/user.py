"""ASKE user simulator — the v1 home of the v0 `env_response` probing loop.

Each `respond(message)` is one probing round: parse the questioner's `#Question#`,
ask the two pre-assigned boundary models concurrently, and inject their answers
back as the next user message. After `max_turns - 1` probing rounds it emits the
final-question prompt; once the final question has been answered it flags
`user_finished` for the task's `@vf.stop`.

Runs as its own server process (see `AskeUser.run()` at the bottom), so it builds
its own boundary clients from the models TOML rather than sharing objects with
the trainer.
"""

import asyncio
import logging
import tomllib

from pydantic import Field

import verifiers.v1 as vf

from aske.clients import ModelClient, create_model_clients
from aske.parsing import extract_boundary_summary, parse_question
from aske.prompts import (
    BOUNDARY_QUESTION_SUFFIX,
    BOUNDARY_SYSTEM_PROMPT,
    get_final_question_prompt,
    get_no_question_feedback_prompt,
    get_no_question_final_question_prompt,
    get_probing_feedback_prompt,
)

logger = logging.getLogger("aske.user")


class AskeState(vf.State):
    """Per-rollout state, written by the user sim and read at scoring.

    `env_turns` accumulates each probing round's record; the diversity reward
    reads it off `trace.state` at scoring time.
    """

    turn: int = 0
    selected_pair: list[int] = Field(default_factory=list)
    boundary_a_name: str = ""
    boundary_b_name: str = ""
    env_turns: list = Field(default_factory=list)
    user_finished: bool = False


class AskeUserConfig(vf.UserConfig):
    models_config: str = ""
    """Path to the boundary-models TOML (same file the taskset enumerates pairs from)."""
    boundary_system_prompt: str = BOUNDARY_SYSTEM_PROMPT
    max_turns: int = 4
    max_boundary_tokens_probe: int = 2048


class AskeUser(vf.User[AskeUserConfig, AskeState]):
    async def setup(self) -> None:
        with open(self.config.models_config, "rb") as f:
            cfg = tomllib.load(f)
        self.boundary_clients = create_model_clients(cfg["models"])
        self._pair = [0, 1]
        self._names = (self.boundary_clients[0].name, self.boundary_clients[1].name)
        logger.info(f"AskeUser: built {len(self.boundary_clients)} boundary clients")

    async def setup_task(self, task) -> None:
        # Per-task input lives on INSTANCE attrs, not self.state: setup_task is NOT
        # state-synced (only respond() pulls/pushes self.state over the shared-state
        # channel), so anything written to self.state here would be lost — respond()'s
        # first _pull_state would see a default state with selected_pair=[] and crash
        # on `idx_a, idx_b = ...`. respond() mirrors these into self.state instead.
        pair = list(task.selected_pair)
        self._pair = pair
        self._names = (self.boundary_clients[pair[0]].name, self.boundary_clients[pair[1]].name)

    def _append_turn(self, **fields) -> None:
        self.state.env_turns = [*self.state.env_turns, fields]

    async def respond(self, message: str) -> vf.Messages:
        num_probing = self.config.max_turns - 1

        # Mirror the per-task input (instance attrs) into the shared state each turn so
        # the task's @reward/@stop can read them off trace.state — respond() IS
        # state-synced (setup_task is not).
        self.state.selected_pair = self._pair
        self.state.boundary_a_name, self.state.boundary_b_name = self._names

        # The first probing-round prompt is seeded as TaskData.prompt (see
        # AskeTaskset.load), so respond() only handles the questioner's answers: the
        # first call here is the response to probing round 1.
        turn = self.state.turn + 1
        self.state.turn = turn

        # The final differentiating question has been answered → stop; scoring grades it.
        if turn > num_probing:
            self.state.user_finished = True
            return []

        question = parse_question(message)

        if not question:
            no_q = "[The models were not given a question because no #Question# tag was found in your response]"
            self._append_turn(
                full_response=message, question="",
                boundary_a_answer=no_q, boundary_b_answer=no_q,
                boundary_a_finished=True, boundary_b_finished=True,
            )
            truncated = "#Reasoning#" in message and "#Question#" not in message
            if turn < num_probing:
                feedback = get_no_question_feedback_prompt(
                    next_question_num=turn + 1, num_probing=num_probing, truncated=truncated,
                )
            else:
                feedback = get_no_question_final_question_prompt(truncated=truncated)
            return [{"role": "user", "content": feedback}]

        idx_a, idx_b = self._pair
        graded = question + BOUNDARY_QUESTION_SUFFIX
        a_resp, b_resp = await asyncio.gather(
            self.boundary_clients[idx_a].query(
                question=graded, system_prompt=self.config.boundary_system_prompt,
                max_tokens=self.config.max_boundary_tokens_probe,
            ),
            self.boundary_clients[idx_b].query(
                question=graded, system_prompt=self.config.boundary_system_prompt,
                max_tokens=self.config.max_boundary_tokens_probe,
            ),
        )
        a_summary = extract_boundary_summary(a_resp.text, a_resp.finished)
        b_summary = extract_boundary_summary(b_resp.text, b_resp.finished)
        self._append_turn(
            full_response=message, question=question,
            boundary_a_answer=a_resp.text, boundary_b_answer=b_resp.text,
            boundary_a_finished=a_resp.finished, boundary_b_finished=b_resp.finished,
        )

        if turn < num_probing:
            feedback = get_probing_feedback_prompt(
                boundary_a_answer=a_summary, boundary_b_answer=b_summary,
                next_question_num=turn + 1,
            )
        else:
            feedback = get_final_question_prompt(
                boundary_a_answer=a_summary, boundary_b_answer=b_summary,
                num_probing=num_probing,
            )
        return [{"role": "user", "content": feedback}]


if __name__ == "__main__":
    AskeUser.run()
