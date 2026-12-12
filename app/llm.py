"""One structured call to the model, with a hard time limit."""

import asyncio
import json
import logging
import os
from typing import Literal

import openai
from pydantic import BaseModel, ConfigDict

log = logging.getLogger(__name__)

MODEL = "claude-haiku-5.5"
TIME_LIMIT_SECONDS = 24  # The contract allows 30 for the whole request.
MAX_TOKENS = 4000  # Includes the model's thinking.


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["clarify", "recommend", "compare", "refuse", "confirm"]
    reply: str
    assessment_names: list[str]
    max_tests: int = 0  # A limit stated by the user; 0 means none.


class ModelUnavailable(Exception):
    """The model gave no usable answer in time."""


class Model:
    def __init__(self):
        self._client = openai.AsyncOpenAI(
            # A placeholder keeps the service able to start when no key is set.
            api_key=os.environ.get("OPENAI_API_KEY") or "missing",
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
            max_retries=1,
        )

    async def decide(self, rules: str, state: str, messages: list[dict]) -> Decision:
        system = [
            {"type": "text", "text": rules, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": state},
        ]
        try:
            async with asyncio.timeout(TIME_LIMIT_SECONDS):
                response = await self._client.chat.completions.create(
                    model=MODEL,
                    max_tokens=MAX_TOKENS,
                    messages=[{"role": "system", "content": system}, *messages],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "decision",
                            "strict": True,
                            "schema": decision_schema(),
                        },
                    },
                )
            if response.usage:
                details = response.usage.prompt_tokens_details
                log.info("tokens in=%s cached=%s out=%s", response.usage.prompt_tokens,
                         details.cached_tokens if details else None,
                         response.usage.completion_tokens)
            return parse_decision(response.choices[0].message.content or "")
        except Exception as error:  # Any failure here must become the fallback, never a 500.
            raise ModelUnavailable(f"{type(error).__name__}: {error}") from error


def decision_schema() -> dict:
    """Strict mode needs every field to be required and has no defaults."""
    schema = Decision.model_json_schema()
    schema["required"] = list(schema["properties"])
    for field in schema["properties"].values():
        field.pop("default", None)
    return schema


def parse_decision(text: str) -> Decision:
    """Read the JSON object, tolerating a code fence or text around it."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the model reply")
    return Decision.model_validate(json.loads(text[start : end + 1]))
