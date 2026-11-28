"""Thin client for any OpenAI-compatible chat API (Groq by default) with retries and
schema-validated structured outputs."""
from __future__ import annotations

import json
import logging
import re
import time
from typing import TypeVar

from openai import APIStatusError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

from .config import settings

log = logging.getLogger("roleradar.llm")
T = TypeVar("T", bound=BaseModel)
_client: OpenAI | None = None


class LLMUnavailable(RuntimeError):
    pass


class DailyQuotaExceeded(RuntimeError):
    """Provider's per-day token/request quota is used up; retrying today is pointless."""


REASONING_EFFORT = __import__("os").environ.get("LLM_REASONING_EFFORT", "low")


def client() -> OpenAI:
    global _client
    if not settings.llm_api_key:
        raise LLMUnavailable("No LLM API key configured (set GROQ_API_KEY).")
    if _client is None:
        _client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url,
                         max_retries=0, timeout=60)
    return _client


def chat(messages: list[dict], *, tools: list[dict] | None = None, fast: bool = False,
         temperature: float = 0.2, json_mode: bool = False, model: str | None = None,
         max_tokens: int = 1200, retries: int = 4):
    kwargs = dict(model=model or (settings.llm_fast_model if fast else settings.llm_model),
                  messages=messages, temperature=temperature, max_tokens=max_tokens)
    if tools:
        kwargs.update(tools=tools, tool_choice="auto", parallel_tool_calls=False)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if kwargs["model"].startswith("openai/gpt-oss"):
        # Hidden reasoning tokens count against the quota; "low" keeps tool loops cheap/fast.
        kwargs["extra_body"] = {"reasoning_effort": REASONING_EFFORT}
    for attempt in range(retries + 1):
        try:
            return client().chat.completions.create(**kwargs)
        except RateLimitError as e:
            if any(k in str(e).lower() for k in ("per day", "perday", "tokens per day")):
                raise DailyQuotaExceeded(str(e)) from e
            wait = _retry_after(e) or 2 ** attempt * 2
            log.warning("rate limited, sleeping %.1fs", wait)
            time.sleep(min(wait, 60))
        except APIStatusError as e:
            # The provider validates tool arguments against the JSON schema; models sometimes
            # emit malformed or off-schema calls. Retry with the validation error as feedback.
            msg = str(e)
            if e.status_code == 400 and ("tool_use_failed" in msg or "validation failed" in msg) \
                    and attempt < 2:
                kwargs["messages"] = messages + [{
                    "role": "system",
                    "content": "Your previous tool call was rejected: " + msg[-300:] +
                               " Call the tool again with arguments that match its schema."}]
                continue
            if e.status_code >= 500 and attempt < retries:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError("LLM request failed after retries")


def _retry_after(e: Exception) -> float | None:
    try:
        h = e.response.headers
        if h.get("retry-after"):
            return float(h["retry-after"])
        m = re.search(r"try again in ([\d.]+)s", str(e))
        return float(m.group(1)) if m else None
    except Exception:
        return None


def structured(prompt: str, schema: type[T], *, fast: bool = False, system: str | None = None,
               temperature: float = 0.0) -> T:
    """Ask for JSON matching `schema`; validate with Pydantic; one self-repair attempt."""
    sys = (system or "You are a precise assistant.") + \
        f"\nRespond ONLY with JSON matching this JSON schema:\n{json.dumps(schema.model_json_schema())}"
    msgs = [{"role": "system", "content": sys}, {"role": "user", "content": prompt}]
    for attempt in range(2):
        out = chat(msgs, fast=fast, json_mode=True, temperature=temperature)
        text = out.choices[0].message.content or "{}"
        try:
            return schema.model_validate_json(text)
        except ValidationError as e:
            if attempt:
                raise
            msgs += [{"role": "assistant", "content": text},
                     {"role": "user", "content": f"That JSON failed validation: {e.errors()[:3]}. "
                                                 "Return corrected JSON only."}]
    raise RuntimeError("unreachable")
