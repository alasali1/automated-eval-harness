"""Thin async LLM client abstraction so the pipeline and judge can be tested with fakes."""

from __future__ import annotations

import os
from typing import Protocol

from pydantic import BaseModel


class LLMClient(Protocol):
    model: str

    async def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        response_model: type[BaseModel] | None = None,
    ) -> str:
        """Return the raw completion text. With `response_model`, the text is JSON conforming to its schema."""
        ...


class OpenAIChatClient:
    """Async OpenAI Chat Completions client.

    With `response_model`, uses strict Structured Outputs: the model is constrained by the API to
    emit JSON matching the Pydantic schema. Transient errors (429/5xx/timeouts) are retried by the SDK.
    """

    def __init__(self, model: str, *, max_retries: int = 4, timeout: float = 60.0):
        from openai import AsyncOpenAI  # imported lazily so offline tests don't need a key

        self.model = model
        self._client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"), max_retries=max_retries, timeout=timeout)

    async def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        response_model: type[BaseModel] | None = None,
    ) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if response_model is None:
            resp = await self._client.chat.completions.create(
                model=self.model, messages=messages, temperature=temperature, seed=7
            )
            return resp.choices[0].message.content or ""
        resp = await self._client.chat.completions.parse(
            model=self.model, messages=messages, temperature=temperature, seed=7, response_format=response_model
        )
        msg = resp.choices[0].message
        if msg.refusal:
            raise RuntimeError(f"model refused to produce structured output: {msg.refusal}")
        return msg.content or ""
