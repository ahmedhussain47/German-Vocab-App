"""OpenRouter client (OpenAI-compatible) for vocabulary generation.

Safety rules:
- Every request names exactly one model. Fallback is done here, client-side, through the
  configured LLM_MODEL + LLM_FALLBACK_MODELS list; OpenRouter's `models` array, the
  auto-router and "~" alias models are never used.
- Free-only guard runs at construction time and covers every model in the list.
- Bounded retries per model plus an overall time budget; on final failure the caller keeps
  using the queue.
"""

from __future__ import annotations

import json
import logging
import random
import re
import threading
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
FALLBACK_MAX_ATTEMPTS = 2  # fallback models get fewer retries than the primary
GENERATION_BUDGET_SECONDS = 300.0  # whole generate() call, across all models


class LLMError(RuntimeError):
    """Generation failed after all retries (caller should fall back to the queue)."""


class MalformedResponseError(ValueError):
    """The model answered, but not with parseable JSON of the expected shape."""


class RequestDeadlineError(TimeoutError):
    """No complete response within the wall-clock limit.

    OpenRouter keeps slow requests alive by sending whitespace, so the HTTP read timeout alone
    can let one request hang for many minutes.
    """


class _ModelUnavailable(Exception):
    """This model failed; the next model in the chain may still work."""


@dataclass
class GenerationJob:
    """One kind of generation: how to build the prompt, the JSON schema, and the parser."""

    build: Callable[[bool], list[dict]]  # json_only_hint -> messages
    schema: dict
    parse: Callable[[dict], GenerationResult]
    max_tokens: int = 12000


@dataclass
class GenerationResult:
    items: list = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)  # (german, reason)
    mode: str = ""
    model: str = ""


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


def _describe(error: Exception | None) -> str:
    if isinstance(error, openai.APIStatusError):
        return f"HTTP {error.status_code}"
    return str(error) if error else "unknown error"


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
        monotonic: Callable[[], float] = time.monotonic,
        budget_seconds: float = GENERATION_BUDGET_SECONDS,
    ):
        config.check_free_model_guard()
        self.config = config
        self.models = config.model_chain
        self.model = self.models[0]
        self.max_attempts = max_attempts
        self.budget_seconds = budget_seconds
        self._sleep = sleep
        self._monotonic = monotonic
        self._mode_index: dict[str, int] = {}  # structured-output mode that works, per model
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

    def mode_for(self, model: str) -> str:
        return MODES[self._mode_index.get(model, 0)]

    @property
    def mode(self) -> str:
        return self.mode_for(self.model)

    # ---- generation ----------------------------------------------------
    def generate(self, count: int, avoid_lemmas: list[str]) -> GenerationResult:
        """Generate and validate up to `count` items, trying each model in the chain in turn.

        Raises LLMError when every model failed, the time budget ran out, or the key was refused.
        """
        job = GenerationJob(
            build=lambda json_only: build_messages(
                count, self.config.vocabulary_level, avoid_lemmas, json_only_hint=json_only
            ),
            schema=VOCAB_JSON_SCHEMA,
            parse=lambda data: validate_items(data["items"]),
        )
        return self.run_job(job)

    def run_job(self, job: GenerationJob) -> GenerationResult:
        """Run one generation job through the model chain (retries, fallback, time budget)."""
        deadline = self._monotonic() + self.budget_seconds
        failures: list[str] = []
        for index, model in enumerate(self.models):
            if self._monotonic() >= deadline:
                failures.append(f"{model}: skipped, time budget used up")
                break
            attempts = (
                self.max_attempts if index == 0 else min(self.max_attempts, FALLBACK_MAX_ATTEMPTS)
            )
            try:
                result = self._generate_with(model, job, attempts, deadline)
            except _ModelUnavailable as e:
                failures.append(f"{model}: {e}")
                if index + 1 < len(self.models):
                    logger.warning(
                        "Model %s failed (%s); falling back to %s", model, e, self.models[index + 1]
                    )
                continue
            result.model = model
            logger.info("Batch produced by model %s (mode=%s)", model, result.mode)
            return result
        if len(self.models) == 1 and failures:
            raise LLMError(failures[0])
        msg = f"All {len(self.models)} models failed: " + "; ".join(failures)
        raise LLMError(msg)

    def _generate_with(
        self, model: str, job: GenerationJob, max_attempts: int, deadline: float
    ) -> GenerationResult:
        """Bounded retries against one model. Raises _ModelUnavailable or LLMError (fatal)."""
        last_error: Exception | None = None
        attempt = 0
        while attempt < max_attempts:
            attempt += 1
            try:
                content = self._request(model, job, deadline)
                data = extract_json(content)
                result = job.parse(data)
                result.mode = self.mode_for(model)
                for german, reason in result.rejected:
                    logger.info("Discarded generated item %r: %s", german, reason)
                if not result.items:
                    msg = "response contained no valid items"
                    raise MalformedResponseError(msg)
                return result
            except openai.APIStatusError as e:
                mode_index = self._mode_index.get(model, 0)
                if _is_response_format_rejection(e) and mode_index < len(MODES) - 1:
                    self._mode_index[model] = mode_index + 1
                    logger.warning(
                        "Model %s rejected structured output; falling back to %s",
                        model,
                        self.mode_for(model),
                    )
                    attempt -= 1  # a mode downgrade is not a failed attempt
                    continue
                if e.status_code in (401, 402, 403):
                    # Same key for every model: falling back would not help.
                    msg = (
                        f"OpenRouter refused the request (HTTP {e.status_code}); check LLM_API_KEY"
                    )
                    raise LLMError(msg) from e
                if e.status_code == 404:
                    msg = "model not found on OpenRouter (HTTP 404)"
                    raise _ModelUnavailable(msg) from e
                retryable = e.status_code == 429 or e.status_code >= 500 or e.status_code == 408
                if not retryable:
                    # e.g. 400 "Provider returned error" for a degraded provider
                    msg = f"provider error HTTP {e.status_code}"
                    raise _ModelUnavailable(msg) from e
                last_error = e
                delay = self._backoff(attempt)
                if e.status_code == 429:
                    retry_after = _retry_after_seconds(e)
                    if retry_after is not None:
                        if retry_after > MAX_RETRY_AFTER_SECONDS:
                            msg = (
                                f"rate limited; Retry-After {retry_after:.0f}s exceeds limit, "
                                "will try again later"
                            )
                            raise _ModelUnavailable(msg) from e
                        delay = retry_after
                    logger.warning("%s rate limit (429); retrying in %.1fs", model, delay)
                else:
                    logger.warning("%s HTTP %s; retrying in %.1fs", model, e.status_code, delay)
            except RequestDeadlineError as e:
                # A model that hangs once will likely hang again: give the next model the time.
                msg = str(e)
                raise _ModelUnavailable(msg) from e
            except (openai.APITimeoutError, openai.APIConnectionError) as e:
                last_error = e
                delay = self._backoff(attempt)
                logger.warning("%s %s; retrying in %.1fs", model, type(e).__name__, delay)
            except MalformedResponseError as e:
                last_error = e
                delay = self._backoff(attempt)
                logger.warning("%s malformed response (%s); retrying in %.1fs", model, e, delay)
            if attempt < max_attempts:
                if self._monotonic() + delay >= deadline:
                    msg = f"time budget used up after {attempt} attempt(s): {_describe(last_error)}"
                    raise _ModelUnavailable(msg)
                self._sleep(delay)
        msg = f"failed after {max_attempts} attempts: {_describe(last_error)}"
        raise _ModelUnavailable(msg)

    def _backoff(self, attempt: int) -> float:
        return min(60.0, 2.0 * (2 ** (attempt - 1))) + random.uniform(0, 1.5)

    def _request(self, model: str, job: GenerationJob, deadline: float) -> str:
        mode = self.mode_for(model)
        remaining = deadline - self._monotonic()
        kwargs: dict = {
            "model": model,
            "messages": job.build(mode != MODE_SCHEMA),
            "temperature": 0.8,
            "max_tokens": job.max_tokens,
        }
        # Never let one request use more than half the budget, so fallbacks still get a turn.
        cap = min(float(self.config.llm_timeout_seconds), self.budget_seconds / 2)
        limit = max(1.0, min(cap, remaining))
        kwargs["timeout"] = limit
        if mode == MODE_SCHEMA:
            kwargs["response_format"] = {"type": "json_schema", "json_schema": job.schema}
        elif mode == MODE_JSON_OBJECT:
            kwargs["response_format"] = {"type": "json_object"}
        response = self._call_with_deadline(kwargs, limit)
        choices = getattr(response, "choices", None)
        if not choices:
            msg = "response had no choices"
            raise MalformedResponseError(msg)
        content = choices[0].message.content
        if not content or not content.strip():
            msg = "empty message content"
            raise MalformedResponseError(msg)
        return content

    def _call_with_deadline(self, kwargs: dict, limit: float):
        """Run the request in a daemon thread and stop waiting for it after `limit` seconds.

        An abandoned request finishes (or times out) in the background and is ignored; being a
        daemon thread it never keeps the process alive.
        """
        box: dict = {}
        done = threading.Event()

        def run() -> None:
            try:
                box["response"] = self._client.chat.completions.create(**kwargs)
            except BaseException as e:
                box["error"] = e
            finally:
                done.set()

        threading.Thread(target=run, name="llm-request", daemon=True).start()
        if not done.wait(limit):
            msg = f"no complete response within {limit:.0f}s"
            raise RequestDeadlineError(msg)
        if "error" in box:
            raise box["error"]
        return box["response"]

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
                listed = {m["id"]: m for m in r.json().get("data", [])}
                for model in self.models:
                    m = listed.get(model)
                    if m is None:
                        results.append((f"{model} listed", False, "not in model list"))
                        continue
                    pricing = m.get("pricing", {})
                    free = all(float(pricing.get(k, 0) or 0) == 0 for k in ("prompt", "completion"))
                    results.append(
                        (
                            f"{model} listed",
                            free or self.config.allow_paid_models,
                            "price 0" if free else f"PAID pricing {pricing}",
                        )
                    )
            except (httpx.HTTPError, ValueError, KeyError) as e:
                results.append(("Model list", False, f"could not list models: {type(e).__name__}"))

        answering = 0
        for index, model in enumerate(self.models):
            if index:
                self._sleep(2)  # be gentle with the free pool
            step = f"{model} answers"
            try:
                resp = self._client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": "Antworte nur mit dem Wort: Hallo"}],
                    max_tokens=1000,
                    timeout=60,
                )
                text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
                answering += bool(text)
                results.append((step, bool(text), repr(text[:40]) if text else "empty reply"))
            except openai.APIStatusError as e:
                results.append((step, False, f"HTTP {e.status_code}"))
            except openai.APIError as e:
                results.append((step, False, type(e).__name__))
        # Fallback models being down is fine as long as one model answers.
        results.append(
            ("At least one model answers", answering > 0, f"{answering}/{len(self.models)}")
        )
        return results
