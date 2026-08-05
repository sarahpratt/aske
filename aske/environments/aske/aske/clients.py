"""Async client wrappers around vLLM (OpenAI-compatible), Anthropic, and Gemini.

A single `ModelClient.query()` interface hides the per-provider differences so
the environment can treat any boundary / cross-check / embedding model uniformly.

Per-model call counters are recorded for every `query()` call so the tracker can
surface per-interval timeout / error rates to wandb during training.
"""

import asyncio
import logging
import os
import re
from collections import defaultdict
from typing import List, NamedTuple, Optional

import anthropic
import httpx
from openai import APITimeoutError as OpenAITimeoutError, AsyncOpenAI


logger = logging.getLogger("aske.clients")


# Per-model call statistics, shared across all ModelClient instances. The
# training reward tracker snapshots this dict each log interval to surface
# per-interval timeout / error rates to wandb.
# model_name -> {"total": N, "errors": N, "timeouts": N,
#                "final_total": N, "final_errors": N, "final_timeouts": N}
_model_call_stats: dict = defaultdict(lambda: {
    "total": 0, "errors": 0, "timeouts": 0,
    "final_total": 0, "final_errors": 0, "final_timeouts": 0,
})


def get_model_call_stats() -> dict:
    """Return a snapshot of per-model call stats."""
    return {name: dict(stats) for name, stats in _model_call_stats.items()}


def reset_model_call_stats() -> None:
    _model_call_stats.clear()


class TokenUsage(NamedTuple):
    input_tokens: int
    output_tokens: int


class ModelResponse(NamedTuple):
    text: str
    finished: bool  # True if model stopped naturally; False if truncated at max_tokens
    usage: Optional[TokenUsage] = None


class ModelClient:
    """Unified async client for vLLM, Anthropic, and Gemini models.

    Used for boundary models, the cross-check solver, and (optionally) any
    additional questioner client.
    """

    def __init__(self, model_config: dict):
        """
        Args:
            model_config: Dict with keys:
                - name: Display name
                - type: "vllm" | "anthropic" | "gemini"
                - model_id: Model identifier
                - base_url: (vLLM only) Full URL to the model endpoint
                - reasoning_effort: (vLLM gpt-oss only) "low" | "medium" | "high"
                - enable_thinking: (vLLM Qwen only) bool
                - thinking_level: (Gemini only) "low" | "medium" | "high"
        """
        self.config = model_config
        self.type = model_config["type"]
        self.name = model_config["name"]

        # Recommended sampling params, threaded from the solver-set TOML (see
        # solver_server/sets/train.toml -> generated solvers_train.toml). Applied
        # per-model in query(); an explicit temperature= arg still overrides.
        # vLLM-only fields (top_k / min_p / repetition_penalty) ride extra_body.
        self.sampling = {
            k: model_config[k]
            for k in ("temperature", "top_p", "top_k", "min_p",
                      "presence_penalty", "repetition_penalty")
            if k in model_config
        }

        if self.type == "vllm":
            base_url = model_config.get("base_url")
            if not base_url:
                raise ValueError(f"vLLM model '{self.name}' requires 'base_url' in config")
            # Keep well below the MCP transport's 300s read timeout on respond() so a
            # stuck solver degrades to PROCESSING_ERROR instead of the transport
            # killing the whole rollout. 120s is generous for a healthy solver
            # (CUDA graphs, <=3 instances/GPU); slower than that means overload.
            # max_retries=0 is load-bearing: the SDK default (2) retries timeouts,
            # so a wedged solver became 3x120s = 360s > the 300s MCP window and the
            # rollout died at the transport before this except path could fire
            # (2026-07-18 bs512 run: 45k deaths, only 57 logged timeouts).
            self.client = AsyncOpenAI(base_url=base_url, api_key="dummy",
                                      timeout=120.0, max_retries=0)
            self.model_id = model_config.get("model_id", model_config["name"])
            self.reasoning_effort = model_config.get("reasoning_effort")
            self.enable_thinking = model_config.get("enable_thinking")
        elif self.type == "anthropic":
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY environment variable not set")
            # max_retries=0 for the same MCP-window reason as the vllm client;
            # rate-limit retries are handled by the explicit loop in query().
            self.client = anthropic.AsyncAnthropic(api_key=api_key, timeout=120.0, max_retries=0)
            self.model_id = model_config["model_id"]
        elif self.type == "gemini":
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY environment variable not set")
            self.client = AsyncOpenAI(
                api_key=api_key,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                timeout=120.0,
                max_retries=0,   # same MCP-window reason as the vllm client
            )
            self.model_id = model_config["model_id"]
            self.thinking_level = model_config.get("thinking_level")
        else:
            raise ValueError(f"Unknown model type: {self.type}")

    def _parse_openai_response(self, response) -> ModelResponse:
        """Parse an OpenAI-format chat completion.

        Harmony-format models like gpt-oss expose chain-of-thought in
        `message.reasoning_content` separately from `message.content`. We
        concatenate both so downstream code sees the full trace.
        """
        choice = response.choices[0]
        msg = choice.message
        content = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", None) or ""
        if reasoning:
            text = f"{reasoning}\n\n{content}" if content else reasoning
        else:
            text = content

        finished = choice.finish_reason == "stop"
        usage = None
        if response.usage:
            usage = TokenUsage(
                input_tokens=response.usage.prompt_tokens or 0,
                output_tokens=response.usage.completion_tokens or 0,
            )
        return ModelResponse(text, finished, usage)

    async def query(
        self,
        question: str,
        system_prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        is_final: bool = False,
    ) -> ModelResponse:
        """Query the model. On error returns ModelResponse("PROCESSING_ERROR", False).

        `is_final=True` flags grading-phase calls separately in the per-model
        call stats so the tracker can distinguish probe vs final error rates.
        """
        _model_call_stats[self.name]["total"] += 1
        if is_final:
            _model_call_stats[self.name]["final_total"] += 1
        try:
            if self.type in ("vllm", "gemini"):
                # Explicit temperature= overrides; else the model's recommended value.
                temp = temperature if temperature is not None else self.sampling.get("temperature")
                kwargs = {
                    "model": self.model_id,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": question},
                    ],
                }
                if temp is not None:
                    kwargs["temperature"] = temp
                if max_tokens is not None:
                    kwargs["max_tokens"] = max_tokens
                # Standard sampling fields from the model's recommended params.
                if "top_p" in self.sampling:
                    kwargs["top_p"] = self.sampling["top_p"]
                if "presence_penalty" in self.sampling:
                    kwargs["presence_penalty"] = self.sampling["presence_penalty"]

                extra_body: dict = {}
                if self.type == "vllm":
                    if self.enable_thinking is not None:
                        extra_body["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
                    # vLLM-only sampling extensions.
                    for k in ("top_k", "min_p", "repetition_penalty"):
                        if k in self.sampling:
                            extra_body[k] = self.sampling[k]
                    if self.reasoning_effort is not None:
                        kwargs["reasoning_effort"] = self.reasoning_effort
                else:  # gemini
                    # Direct reasoning_effort kwarg is silently dropped by older
                    # openai SDKs; pass through extra_body instead.
                    if self.thinking_level is not None:
                        extra_body["reasoning_effort"] = self.thinking_level
                if extra_body:
                    kwargs["extra_body"] = extra_body

                # Retry on transient connect errors. Local self-judge calls hit
                # `localhost:18000` (the trainer's inference vllm) which prime-rl
                # briefly closes during weight-broadcast pauses — a stray
                # ConnectError there would kill the orchestrator otherwise.
                # Boundary-model calls via an SSH tunnel also benefit if the
                # tunnel blips momentarily.
                last_exc = None
                for attempt in range(5):
                    try:
                        response = await self.client.chat.completions.create(**kwargs)
                        return self._parse_openai_response(response)
                    except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError) as e:
                        last_exc = e
                        backoff = 2 ** attempt  # 1, 2, 4, 8, 16 s
                        logger.warning(
                            f"{self.name}: transient connect error ({type(e).__name__}: {e}); "
                            f"retry {attempt + 1}/5 in {backoff}s"
                        )
                        await asyncio.sleep(backoff)
                    except Exception as e:
                        error_msg = str(e)
                        if "max_tokens" in error_msg and "too large" in error_msg and max_tokens is not None:
                            logger.warning(f"Context length error for {self.name}, retrying without max_tokens")
                            kwargs.pop("max_tokens", None)
                            response = await self.client.chat.completions.create(**kwargs)
                            return self._parse_openai_response(response)
                        raise
                # All retries exhausted — re-raise the last connect error.
                raise last_exc  # type: ignore[misc]

            elif self.type == "anthropic":
                max_retries = 5
                for attempt in range(max_retries):
                    try:
                        response = await self.client.messages.create(
                            model=self.model_id,
                            max_tokens=max_tokens if max_tokens is not None else 5000,
                            system=system_prompt,
                            messages=[{"role": "user", "content": question}],
                        )
                        text = response.content[0].text
                        finished = response.stop_reason == "end_turn"
                        usage = None
                        if response.usage:
                            usage = TokenUsage(
                                input_tokens=response.usage.input_tokens or 0,
                                output_tokens=response.usage.output_tokens or 0,
                            )
                        return ModelResponse(text, finished, usage)
                    except anthropic.RateLimitError as e:
                        match = re.search(
                            r'try again in (\d+\.?\d*)\s*(second|minute|hour)',
                            str(e), re.I,
                        )
                        if match:
                            wait_time = float(match.group(1))
                            unit = match.group(2).lower()
                            if 'minute' in unit:
                                wait_time *= 60
                            elif 'hour' in unit:
                                wait_time *= 3600
                        else:
                            wait_time = 2 ** attempt * 10
                        if attempt < max_retries - 1:
                            logger.warning(
                                f"Rate limit for {self.name}, waiting {wait_time:.1f}s "
                                f"(attempt {attempt + 1}/{max_retries})"
                            )
                            await asyncio.sleep(wait_time)
                        else:
                            raise

        except Exception as e:
            is_timeout = isinstance(e, (
                OpenAITimeoutError,
                anthropic.APITimeoutError,
                httpx.TimeoutException,
                asyncio.TimeoutError,
            ))
            _model_call_stats[self.name]["errors"] += 1
            if is_timeout:
                _model_call_stats[self.name]["timeouts"] += 1
            if is_final:
                _model_call_stats[self.name]["final_errors"] += 1
                if is_timeout:
                    _model_call_stats[self.name]["final_timeouts"] += 1
            kind = "TIMEOUT" if is_timeout else "ERROR"
            logger.error(f"{kind} querying {self.name}: {e}")
            return ModelResponse("PROCESSING_ERROR", False, None)

    async def query_batch(
        self,
        questions: List[str],
        system_prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        is_final: bool = False,
    ) -> List[ModelResponse]:
        return await asyncio.gather(*[
            self.query(q, system_prompt, max_tokens=max_tokens,
                       temperature=temperature, is_final=is_final)
            for q in questions
        ])

    def __repr__(self):
        return f"ModelClient({self.name}, type={self.type})"


def create_model_clients(model_configs: List[dict]) -> List[ModelClient]:
    return [ModelClient(c) for c in model_configs]


def get_model_by_name(models: List[dict], name: str) -> Optional[dict]:
    for m in models:
        if m["name"] == name:
            return m
    return None


class EmbeddingClient:
    """Client for an embedding model served via vLLM (OpenAI-compatible /v1/embeddings).

    `truncate_tokens` is passed to vLLM as `truncate_prompt_tokens`, which makes
    the server silently truncate over-length inputs instead of erroring. Set
    just below the model's max sequence length (e.g. 510 for a 512-cap model).
    """

    def __init__(
        self,
        base_url: str,
        model_id: str,
        name: str = "embedder",
        timeout: float = 30.0,
        truncate_tokens: int | None = 510,
    ):
        self.base_url = base_url
        self.model_id = model_id
        self.name = name
        self.truncate_tokens = truncate_tokens
        self.client = AsyncOpenAI(base_url=base_url, api_key="dummy", timeout=timeout)

    async def encode(self, text: str) -> Optional[List[float]]:
        """Return the embedding vector for text, or None on failure."""
        if not text:
            return None
        try:
            kwargs = {"model": self.model_id, "input": text}
            if self.truncate_tokens is not None:
                kwargs["extra_body"] = {"truncate_prompt_tokens": self.truncate_tokens}
            resp = await self.client.embeddings.create(**kwargs)
            return resp.data[0].embedding
        except Exception as e:
            logger.warning(f"Embedding call failed for {self.name}: {e}")
            return None
