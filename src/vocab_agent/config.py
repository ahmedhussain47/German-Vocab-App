"""Configuration loaded from environment variables (.env)."""

from __future__ import annotations

import os
import re
from datetime import time
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"

_TIME_RE = re.compile(r"^([01]?\d|2[0-3]):[0-5]\d$")


class ConfigError(ValueError):
    """Raised when the configuration is invalid or unsafe."""


class Config(BaseModel):
    """Application settings. Secrets are SecretStr so they never show in repr/logs."""

    telegram_bot_token: SecretStr = SecretStr("")
    telegram_chat_id: str = ""

    llm_base_url: str = OPENROUTER_BASE_URL
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = DEFAULT_MODEL
    llm_fallback_models: list[str] = Field(default_factory=list)
    allow_paid_models: bool = False
    openrouter_app_name: str = "German B2 Vocab Agent"
    openrouter_site_url: str = ""
    llm_timeout_seconds: int = Field(default=150, ge=5)
    llm_batch_size: int = Field(default=6, ge=1, le=50)

    daily_word_limit: int = Field(default=20, ge=1, le=200)
    notification_interval_minutes: int = Field(default=30, ge=1)
    timezone: str = "Europe/Berlin"
    daily_start_time: str = "08:00"
    daily_end_time: str = "17:30"
    send_first_immediately: bool = True
    # Repetition of today's words after the new-word window. Empty = off. "00:00" = midnight.
    review_end_time: str = ""
    review_interval_minutes: int = Field(default=15, ge=5)
    # The user's own word list, sent before AI-generated words.
    special_words_file: str = "data/special_words.json"
    special_daily_limit: int = Field(default=40, ge=1, le=200)
    special_words_per_tick: int = Field(default=2, ge=1, le=5)
    # Path to a Piper voice model (.onnx). Empty = no pronunciation audio.
    pronunciation_voice: str = ""
    # English -> German pattern packs: N words per message, one message per interval. 0 = off.
    pattern_pack_size: int = Field(default=10, ge=0, le=20)
    pattern_pack_interval_minutes: int = Field(default=60, ge=15)
    # Packs run from DAILY_START_TIME until this time. "00:00" = midnight; empty = DAILY_END_TIME.
    pattern_end_time: str = "00:00"
    pattern_min_zipf: float = Field(default=3.5, ge=0, le=7)
    pattern_bank_file: str = "data/pattern_bank.txt"

    vocabulary_level: str = "B2"
    database_path: str = "data/vocabulary.db"

    @field_validator("daily_start_time", "daily_end_time")
    @classmethod
    def _validate_time(cls, v: str) -> str:
        if not _TIME_RE.match(v.strip()):
            msg = f"Time must be HH:MM, got {v!r}"
            raise ValueError(msg)
        return v.strip()

    @field_validator("review_end_time", "pattern_end_time")
    @classmethod
    def _validate_review_end(cls, v: str) -> str:
        v = v.strip()
        if v in ("", "24:00"):
            return "00:00" if v else ""
        if not _TIME_RE.match(v):
            msg = f"REVIEW_END_TIME must be HH:MM, got {v!r}"
            raise ValueError(msg)
        return v

    @field_validator("timezone")
    @classmethod
    def _validate_tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except Exception as e:
            msg = f"Invalid timezone: {v!r}"
            raise ValueError(msg) from e
        return v

    @model_validator(mode="after")
    def _validate_window(self) -> Config:
        if self.start_time >= self.end_time:
            msg = "DAILY_START_TIME must be before DAILY_END_TIME"
            raise ValueError(msg)
        end = self.review_end
        if self.review_enabled and end is not None and end <= self.end_time:
            msg = "REVIEW_END_TIME must be after DAILY_END_TIME (or 00:00 for midnight)"
            raise ValueError(msg)
        return self

    # ---- derived values -------------------------------------------------
    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    @property
    def start_time(self) -> time:
        h, m = self.daily_start_time.split(":")
        return time(int(h), int(m))

    @property
    def end_time(self) -> time:
        h, m = self.daily_end_time.split(":")
        return time(int(h), int(m))

    @property
    def review_enabled(self) -> bool:
        return bool(self.review_end_time)

    @property
    def review_end(self) -> time | None:
        """End of the review window; None means midnight (end of the local day)."""
        if not self.review_end_time or self.review_end_time in ("00:00", "0:00"):
            return None
        h, m = self.review_end_time.split(":")
        return time(int(h), int(m))

    def in_pattern_hours(self, t: time) -> bool:
        """True between DAILY_START_TIME and PATTERN_END_TIME (midnight by default)."""
        if t < self.start_time:
            return False
        if not self.pattern_end_time:
            return t <= self.end_time
        if self.pattern_end_time in ("00:00", "0:00"):
            return True
        h, m = self.pattern_end_time.split(":")
        return t <= time(int(h), int(m))

    def in_review_hours(self, t: time) -> bool:
        """True between DAILY_START_TIME and REVIEW_END_TIME when reviews are enabled."""
        if not self.review_enabled or t < self.start_time:
            return False
        end = self.review_end
        return end is None or t <= end

    @property
    def database_file(self) -> Path:
        return Path(self.database_path)

    @property
    def lock_file(self) -> Path:
        return self.database_file.with_suffix(".lock")

    @property
    def queue_refill_threshold(self) -> int:
        """Refill when fewer than two days' worth of items are queued."""
        return self.daily_word_limit * 2

    @property
    def model_is_free(self) -> bool:
        return self.llm_model.strip().endswith(":free")

    @property
    def model_chain(self) -> list[str]:
        """Primary model followed by fallbacks, in order, without duplicates."""
        chain: list[str] = []
        for m in [self.llm_model, *self.llm_fallback_models]:
            m = m.strip()
            if m and m not in chain:
                chain.append(m)
        return chain

    def secrets(self) -> list[str]:
        """Secret values that must never appear in logs or output."""
        return [
            s
            for s in (
                self.telegram_bot_token.get_secret_value(),
                self.llm_api_key.get_secret_value(),
            )
            if s
        ]

    def missing_telegram(self) -> list[str]:
        missing = []
        if not self.telegram_bot_token.get_secret_value():
            missing.append("TELEGRAM_BOT_TOKEN")
        if not self.telegram_chat_id:
            missing.append("TELEGRAM_CHAT_ID")
        return missing

    def missing_llm(self) -> list[str]:
        missing = []
        if not self.llm_api_key.get_secret_value():
            missing.append("LLM_API_KEY")
        if not self.llm_model:
            missing.append("LLM_MODEL")
        return missing

    def llm_key_problem(self) -> str | None:
        """Catch keys meant for another provider before they are sent to OpenRouter."""
        key = self.llm_api_key.get_secret_value()
        if key and "openrouter.ai" in self.llm_base_url and not key.startswith("sk-or-"):
            return "LLM_API_KEY is not an OpenRouter key (expected it to start with 'sk-or-')"
        return None

    def check_free_model_guard(self) -> None:
        """Validate LLM_MODEL and every LLM_FALLBACK_MODELS entry.

        "~" alias models (which OpenRouter may repoint at any time) are always refused.
        Models not ending in ":free" are refused unless ALLOW_PAID_MODELS=true.
        """
        for name, models in (
            ("LLM_MODEL", [self.llm_model]),
            ("LLM_FALLBACK_MODELS", self.llm_fallback_models),
        ):
            for model in models:
                m = model.strip()
                if m.startswith("~"):
                    msg = f"{name} contains alias model {m!r}; '~' aliases are not allowed"
                    raise ConfigError(msg)
                if not self.allow_paid_models and not m.endswith(":free"):
                    msg = (
                        f"{name} contains {m!r}, which is not a free model (must end in "
                        "':free'). Set ALLOW_PAID_MODELS=true to override."
                    )
                    raise ConfigError(msg)


def _bool(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _list(value: str | None) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


def _str(env: dict[str, str], key: str, default: str) -> str:
    v = env.get(key)
    return v.strip() if v and v.strip() else default


def load_config(env_path: str | None = None) -> Config:
    """Load settings from the environment, after reading .env (does not override real env)."""
    from dotenv import dotenv_values

    file_values = {k: v for k, v in dotenv_values(env_path or ".env").items() if v is not None}
    env: dict[str, str] = {**file_values, **{k: v for k, v in os.environ.items() if v}}

    return Config(
        telegram_bot_token=SecretStr(_str(env, "TELEGRAM_BOT_TOKEN", "")),
        telegram_chat_id=_str(env, "TELEGRAM_CHAT_ID", ""),
        llm_base_url=_str(env, "LLM_BASE_URL", OPENROUTER_BASE_URL).rstrip("/"),
        llm_api_key=SecretStr(_str(env, "LLM_API_KEY", "")),
        llm_model=_str(env, "LLM_MODEL", DEFAULT_MODEL),
        llm_fallback_models=_list(env.get("LLM_FALLBACK_MODELS")),
        allow_paid_models=_bool(env.get("ALLOW_PAID_MODELS"), False),
        openrouter_app_name=_str(env, "OPENROUTER_APP_NAME", "German B2 Vocab Agent"),
        openrouter_site_url=_str(env, "OPENROUTER_SITE_URL", ""),
        llm_timeout_seconds=int(_str(env, "LLM_TIMEOUT_SECONDS", "150")),
        llm_batch_size=int(_str(env, "LLM_BATCH_SIZE", "6")),
        daily_word_limit=int(_str(env, "DAILY_WORD_LIMIT", "20")),
        notification_interval_minutes=int(_str(env, "NOTIFICATION_INTERVAL_MINUTES", "30")),
        timezone=_str(env, "TIMEZONE", "Europe/Berlin"),
        daily_start_time=_str(env, "DAILY_START_TIME", "08:00"),
        daily_end_time=_str(env, "DAILY_END_TIME", "17:30"),
        send_first_immediately=_bool(env.get("SEND_FIRST_IMMEDIATELY"), True),
        review_end_time=_str(env, "REVIEW_END_TIME", ""),
        review_interval_minutes=int(_str(env, "REVIEW_INTERVAL_MINUTES", "15")),
        special_words_file=_str(env, "SPECIAL_WORDS_FILE", "data/special_words.json"),
        special_daily_limit=int(_str(env, "SPECIAL_DAILY_LIMIT", "40")),
        special_words_per_tick=int(_str(env, "SPECIAL_WORDS_PER_TICK", "2")),
        pronunciation_voice=_str(env, "PRONUNCIATION_VOICE", ""),
        pattern_pack_size=int(_str(env, "PATTERN_PACK_SIZE", "10")),
        pattern_pack_interval_minutes=int(_str(env, "PATTERN_PACK_INTERVAL_MINUTES", "60")),
        pattern_end_time=(env.get("PATTERN_END_TIME") or "00:00").strip(),
        pattern_min_zipf=float(_str(env, "PATTERN_MIN_ZIPF", "3.5")),
        pattern_bank_file=_str(env, "PATTERN_BANK_FILE", "data/pattern_bank.txt"),
        vocabulary_level=_str(env, "VOCABULARY_LEVEL", "B2"),
        database_path=_str(env, "DATABASE_PATH", "data/vocabulary.db"),
    )
