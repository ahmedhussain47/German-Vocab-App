"""OpenRouter client (OpenAI-compatible) for vocabulary generation.

Safety rules:
- Exactly one configured model is ever used; no `models` fallback array, no auto-router.
- Free-only guard runs at construction time.
- Bounded retries with backoff; on final failure the caller keeps using the queue.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx
import openai
from openai import OpenAI
from pydantic import ValidationError

from vocab_agent.config import Config
from vocab_agent.models import VocabularyItem
from vocab_agent.prompts import VOCAB_JSON_SCHEMA, build_messages

logger = logging.getLogger(__name__)

# Structured-output strategies, tried in this order until one is accepted by the model.
MODE_SCHEMA = "json_schema"
MODE_JSON_OBJECT = "json_object"
MODE_PROMPT = "prompt_only"
MODES = (MODE_SCHEMA, MODE_JSON_OBJECT, MODE_PROMPT)

MAX_RETRY_AFTER_SECONDS = 120.0


class LLMError(RuntimeError):
    """Generation failed after all retries (caller should fall back to the queue)."""


class MalformedResponseError(ValueError):
    """The model answered, but not with parseable JSON of the expected shape."""


@dataclass
class GenerationResult:
    items: list[VocabularyItem] = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)  # (german, reason)
    mode: str = ""


def extract_json(content: str) -> dict:
    """Parse a JSON object from model output, tolerating code fences or stray text."""
    text = content.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            msg = "no JSON object found in response"
            raise MalformedResponseError(msg) from None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError as e:
            msg = f"invalid JSON: {e.msg}"
            raise MalformedResponseError(msg) from e
    if isinstance(data, list):
        data = {"items": data}
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        msg = "JSON has no 'items' array"
        raise MalformedResponseError(msg)
    return data


def validate_items(raw_items: list) -> GenerationResult:
    """Validate raw dicts with Pydantic; drop invalid ones and in-batch lemma duplicates."""
    result = GenerationResult()
    seen: set[str] = set()
    for raw in raw_items:
        label = str(raw.get("german", "?")) if isinstance(raw, dict) else "?"
        if not isinstance(raw, dict):
            result.rejected.append((label, "not an object"))
            continue
        try:
            item = VocabularyItem.model_validate(raw)
        except ValidationError as e:
            reason = "; ".join(
                f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()
            )
            result.rejected.append((label, reason))
            continue
        if item.lemma in seen:
            result.rejected.append((label, "duplicate lemma within batch"))
            continue
        seen.add(item.lemma)
        result.items.append(item)
    return result


def _retry_after_seconds(error: openai.APIStatusError) -> float | None:
    headers = getattr(error.response, "headers", None) or {}
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _is_response_format_rejection(error: openai.APIStatusError) -> bool:
    text = str(error).lower()
    return error.status_code in (400, 404, 422) and any(
        k in text for k in ("response_format", "json_schema", "structured", "json mode", "schema")
    )


class LLMClient:
    def __init__(
        self,
        config: Config,
        client: OpenAI | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = 4,
    ):
        config.check_free_model_guard()
        self.config = config
        self.model = config.llm_model
        self.max_attempts = max_attempts
        self._sleep = sleep
        self._mode_index = 0
        self._client = client or OpenAI(
            base_url=config.llm_base_url,
            api_key=config.llm_api_key.get_secret_value() or "missing",
            timeout=config.llm_timeout_seconds,
            max_retries=0,  # we implement our own bounded retry policy
            default_headers=self._attribution_headers(),
        )

    def _attribution_headers(self) -> dict[str, str]:
        headers = {"X-Title": self.config.openrouter_app_name}
        if self.config.openrouter_site_url:
            headers["HTTP-Referer"] = self.config.openrouter_site_url
        return headers

    @property
    def mode(self) -> str:
        return MODES[self._mode_index]

    # ---- generation ----------------------------------------------------
    def generate(self, count: int, avoid_lemmas: list[str]) -> GenerationResult:
        """Generate and validate up to `count` items. Raises LLMError after bounded retries."""
        last_error: Exception | None = None
        attempt = 0
        while attempt < self.max_attempts:
            attempt += 1
            try:
                content = self._request(count, avoid_lemmas)
                data = extract_json(content)
                result = validate_items(data["items"])
                result.mode = self.mode
                for german, reason in result.rejected:
                    logger.info("Discarded generated item %r: %s", german, reason)
                if not result.items:
                    msg = "response contained no valid items"
                    raise MalformedResponseError(msg)
                return result
            except openai.APIStatusError as e:
                if _is_response_format_rejection(e) and self._mode_index < len(MODES) - 1:
                    self._mode_index += 1
                    logger.warning(
                        "Model rejected structured output; falling back to %s", self.mode
                    )
                    attempt -= 1  # a mode downgrade is not a failed attempt
                    continue
                if e.status_code in (401, 402, 403):
                    msg = (
                        f"OpenRouter refused the request (HTTP {e.status_code}); check LLM_API_KEY"
                    )
                    raise LLMError(msg) from e
                if e.status_code == 404:
                    msg = f"Model {self.model!r} not found on OpenRouter (HTTP 404)"
                    raise LLMError(msg) from e
                retryable = e.status_code == 429 or e.status_code >= 500 or e.status_code == 408
                if not retryable:
                    msg = f"OpenRouter error HTTP {e.status_code}"
                    raise LLMError(msg) from e
                last_error = e
                delay = self._backoff(attempt)
                if e.status_code == 429:
                    retry_after = _retry_after_seconds(e)
                    if retry_after is not None:
                        if retry_after > MAX_RETRY_AFTER_SECONDS:
                            msg = (
                                f"Rate limited by OpenRouter; Retry-After {retry_after:.0f}s "
                                "exceeds limit, will try again later"
                            )
                            raise LLMError(msg) from e
                        delay = retry_after
                    logger.warning("OpenRouter rate limit (429); retrying in %.1fs", delay)
                else:
                    logger.warning("OpenRouter HTTP %s; retrying in %.1fs", e.status_code, delay)
            except (openai.APITimeoutError, openai.APIConnectionError) as e:
                last_error = e
                delay = self._backoff(attempt)
                logger.warning("OpenRouter %s; retrying in %.1fs", type(e).__name__, delay)
            except MalformedResponseError as e:
                last_error = e
                delay = self._backoff(attempt)
                logger.warning("Malformed LLM response (%s); retrying in %.1fs", e, delay)
            if attempt < self.max_attempts:
                self._sleep(delay)
        msg = f"Generation failed after {self.max_attempts} attempts: {last_error}"
        raise LLMError(msg)

    def _backoff(self, attempt: int) -> float:
        return min(60.0, 2.0 * (2 ** (attempt - 1))) + random.uniform(0, 1.5)

    def _request(self, count: int, avoid_lemmas: list[str]) -> str:
        mode = self.mode
        kwargs: dict = {
            "model": self.model,
            "messages": build_messages(
                count,
                self.config.vocabulary_level,
                avoid_lemmas,
                json_only_hint=mode != MODE_SCHEMA,
            ),
            "temperature": 0.8,
            "max_tokens": 12000,
        }
        if mode == MODE_SCHEMA:
            kwargs["response_format"] = {"type": "json_schema", "json_schema": VOCAB_JSON_SCHEMA}
        elif mode == MODE_JSON_OBJECT:
            kwargs["response_format"] = {"type": "json_object"}
        response = self._client.chat.completions.create(**kwargs)
        choices = getattr(response, "choices", None)
        if not choices:
            msg = "response had no choices"
            raise MalformedResponseError(msg)
        content = choices[0].message.content
        if not content or not content.strip():
            msg = "empty message content"
            raise MalformedResponseError(msg)
        return content

    # ---- connectivity check ----------------------------------------------
    def check_connectivity(self) -> list[tuple[str, bool, str]]:
        """Check key, model existence/price, and one tiny completion. Returns (step, ok, detail)."""
        results: list[tuple[str, bool, str]] = []
        base = self.config.llm_base_url
        key = self.config.llm_api_key.get_secret_value()
        headers = {"Authorization": f"Bearer {key}", **self._attribution_headers()}
        with httpx.Client(timeout=30) as http:
            try:
                r = http.get(f"{base}/key", headers=headers)
                if r.status_code == 200:
                    info = r.json().get("data", {})
                    detail = f"valid (free tier: {info.get('is_free_tier', '?')})"
                    results.append(("API key", True, detail))
                else:
                    results.append(("API key", False, f"HTTP {r.status_code}"))
            except httpx.HTTPError as e:
                results.append(("API key", False, f"network error: {type(e).__name__}"))

            try:
                r = http.get(f"{base}/models")
                r.raise_for_status()
                models = {m["id"]: m for m in r.json().get("data", [])}
                m = models.get(self.model)
                if m is None:
                    results.append(("Model exists", False, f"{self.model} not in model list"))
                else:
                    pricing = m.get("pricing", {})
                    free = all(float(pricing.get(k, 0) or 0) == 0 for k in ("prompt", "completion"))
                    results.append(("Model exists", True, self.model))
                    results.append(
                        (
                            "Model is free",
                            free or self.config.allow_paid_models,
                            "price 0" if free else f"PAID pricing {pricing}",
                        )
                    )
            except (httpx.HTTPError, ValueError, KeyError) as e:
                results.append(
                    ("Model exists", False, f"could not list models: {type(e).__name__}")
                )

        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "Antworte nur mit dem Wort: Hallo"}],
                max_tokens=200,
            )
            text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
            results.append(("Tiny completion", bool(text), repr(text[:40]) or "empty"))
        except openai.APIStatusError as e:
            results.append(("Tiny completion", False, f"HTTP {e.status_code}"))
        except openai.APIError as e:
            results.append(("Tiny completion", False, type(e).__name__))
        return results
