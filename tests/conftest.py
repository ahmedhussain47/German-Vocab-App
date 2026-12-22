"""Shared fixtures and fakes. No test touches the network."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx2
import openai
import pytest
from pydantic import SecretStr

from vocab_agent.agent import VocabularyAgent
from vocab_agent.config import Config
from vocab_agent.database import Database
from vocab_agent.llm import LLMClient
from vocab_agent.telegram_sender import SendOutcome, SendResult

BERLIN = ZoneInfo("Europe/Berlin")
FAKE_TOKEN = "123456789:AAFakeTelegramTokenValueForTests_xyz"
FAKE_KEY = "sk-or-v1-fakeopenrouterkeyfortests0123456789"


def make_item(german: str, **overrides) -> dict:
    base = {
        "german": german,
        "lemma": german.lower(),
        "meaning": "test meaning",
        "category": "adverb",
        "cefr_level": "B2",
        "example": f"Das ist ein Beispiel mit {german}.",
        "translation": f"This is an example with {german}.",
        "grammar": "Some note.",
        "article": None,
        "plural": None,
        "prepositions": None,
        "cases": None,
    }
    base.update(overrides)
    return base


def completion(content: str | None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def batch_json(*words: str) -> str:
    return json.dumps({"items": [make_item(w) for w in words]})


def status_error(code: int, message: str = "error", headers: dict | None = None):
    req = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp = httpx2.Response(code, headers=headers or {}, request=req)
    cls = {
        400: openai.BadRequestError,
        401: openai.AuthenticationError,
        404: openai.NotFoundError,
        429: openai.RateLimitError,
    }.get(code, openai.InternalServerError if code >= 500 else openai.APIStatusError)
    return cls(message, response=resp, body=None)


def timeout_error():
    return openai.APITimeoutError(request=httpx2.Request("POST", "https://openrouter.ai"))


class FakeCompletions:
    """Returns/raises queued responses in order and records each request's kwargs."""

    def __init__(self, responses: list):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return completion(r) if isinstance(r, str) or r is None else r


class FakeOpenAI:
    def __init__(self, responses: list):
        self.chat = SimpleNamespace(completions=FakeCompletions(responses))

    @property
    def calls(self) -> list[dict]:
        return self.chat.completions.calls


class FakeTelegram:
    def __init__(self, outcomes: list[SendResult] | None = None):
        self.outcomes = list(outcomes or [])
        self.sent: list[str] = []
        self.voices: list[tuple[bytes, int | None]] = []
        self.voice_outcomes: list[SendResult] = []
        self._next_id = 100

    def is_configured(self) -> bool:
        return True

    def send_voice(self, ogg: bytes, reply_to: int | None = None) -> SendResult:
        self.voices.append((ogg, reply_to))
        if self.voice_outcomes:
            return self.voice_outcomes.pop(0)
        self._next_id += 1
        return SendResult(SendOutcome.OK, message_id=self._next_id)

    def send_html(self, text: str) -> SendResult:
        self.sent.append(text)
        if self.outcomes:
            return self.outcomes.pop(0)
        self._next_id += 1
        return SendResult(SendOutcome.OK, message_id=self._next_id)


class Clock:
    def __init__(self, dt: datetime):
        self.dt = dt

    def __call__(self) -> datetime:
        return self.dt.astimezone(UTC)

    def set(self, dt: datetime) -> None:
        self.dt = dt


@pytest.fixture
def config(tmp_path) -> Config:
    return Config(
        telegram_bot_token=SecretStr(FAKE_TOKEN),
        telegram_chat_id="42",
        llm_api_key=SecretStr(FAKE_KEY),
        llm_model="test/model:free",
        database_path=str(tmp_path / "vocab.db"),
        special_words_file=str(tmp_path / "special_words.json"),
        pattern_bank_file=str(tmp_path / "pattern_bank.txt"),
        llm_batch_size=5,
        daily_word_limit=20,
        pattern_min_zipf=0,  # frequency rule has its own tests (test_patterns.py)
    )


@pytest.fixture
def db(config) -> Database:
    return Database(config.database_path)


def make_llm(config: Config, responses: list) -> tuple[LLMClient, FakeOpenAI]:
    fake = FakeOpenAI(responses)
    return LLMClient(config, client=fake, sleep=lambda _s: None), fake


def make_agent(config, db, llm_responses=None, telegram=None, now=None):
    llm, fake = make_llm(config, llm_responses or [])
    clock = Clock(now or datetime(2026, 3, 10, 9, 0, tzinfo=BERLIN))
    agent = VocabularyAgent(
        config, db=db, llm=llm, telegram=telegram or FakeTelegram(), clock=clock
    )
    return agent, clock, fake
