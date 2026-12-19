import logging

import httpx
import pytest
from telegram.error import BadRequest, Forbidden, NetworkError, RetryAfter, TimedOut

from tests.conftest import FAKE_KEY, FAKE_TOKEN
from vocab_agent.config import Config, load_config
from vocab_agent.main import RedactingFilter, main, setup_logging
from vocab_agent.telegram_sender import SendOutcome, classify_error


def test_secrets_not_in_repr(config):
    text = repr(config) + str(config) + config.model_dump_json()
    assert FAKE_TOKEN not in text
    assert FAKE_KEY not in text


def test_redacting_filter_scrubs_messages_args_and_tracebacks(config, capsys):
    setup_logging(config)
    log = logging.getLogger("vocab_agent.test")
    log.info("url https://api.telegram.org/bot%s/sendMessage", FAKE_TOKEN)
    log.warning("key=" + FAKE_KEY)
    try:
        raise RuntimeError(f"boom {FAKE_TOKEN}")
    except RuntimeError:
        log.exception("failed")
    out = capsys.readouterr().out
    assert FAKE_TOKEN not in out and FAKE_KEY not in out
    assert out.count("***") >= 3


def test_httpx_info_logs_suppressed(config):
    setup_logging(config)
    assert logging.getLogger("httpx").getEffectiveLevel() >= logging.WARNING


def test_redactor_ignores_short_values():
    f = RedactingFilter(["", "abc"])
    assert f.secrets == []


def test_cli_does_not_print_secrets(tmp_path, monkeypatch, capsys):
    env = tmp_path / ".env"
    env.write_text(
        f"TELEGRAM_BOT_TOKEN={FAKE_TOKEN}\nTELEGRAM_CHAT_ID=42\nLLM_API_KEY={FAKE_KEY}\n"
        f"LLM_MODEL=test/model:free\nDATABASE_PATH={tmp_path / 'v.db'}\n",
        encoding="utf-8",
    )
    for key in ("TELEGRAM_BOT_TOKEN", "LLM_API_KEY", "LLM_MODEL", "DATABASE_PATH"):
        monkeypatch.delenv(key, raising=False)
    for cmd in ("queue", "today", "next"):
        assert main(["--env", str(env), cmd]) == 0
    out = capsys.readouterr().out
    assert FAKE_TOKEN not in out and FAKE_KEY not in out


def test_start_refuses_paid_model(tmp_path, monkeypatch, capsys):
    env = tmp_path / ".env"
    env.write_text(
        f"TELEGRAM_BOT_TOKEN={FAKE_TOKEN}\nTELEGRAM_CHAT_ID=42\nLLM_API_KEY={FAKE_KEY}\n"
        f"LLM_MODEL=openai/gpt-5\nDATABASE_PATH={tmp_path / 'v.db'}\n",
        encoding="utf-8",
    )
    for key in ("LLM_MODEL", "ALLOW_PAID_MODELS"):
        monkeypatch.delenv(key, raising=False)
    assert main(["--env", str(env), "start"]) == 2
    assert "not a free model" in capsys.readouterr().out


def test_load_config_defaults_to_openrouter(tmp_path, monkeypatch):
    for key in ("LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text("LLM_API_KEY=x\n", encoding="utf-8")
    cfg = load_config(str(env))
    assert cfg.llm_base_url == "https://openrouter.ai/api/v1"
    assert cfg.llm_model.endswith(":free")


def test_invalid_window_rejected():
    with pytest.raises(ValueError):
        Config(daily_start_time="18:00", daily_end_time="08:00")
    with pytest.raises(ValueError):
        Config(timezone="Mars/Olympus")


# ---- Telegram error classification --------------------------------------
def _with_cause(err, cause):
    err.__cause__ = cause
    return err


@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (RetryAfter(10), SendOutcome.RETRY),
        (_with_cause(NetworkError("x"), httpx.ConnectError("dns")), SendOutcome.RETRY),
        (_with_cause(TimedOut(), httpx.ConnectTimeout("c")), SendOutcome.RETRY),
        (TimedOut(), SendOutcome.UNCERTAIN),
        (_with_cause(NetworkError("x"), httpx.ReadError("r")), SendOutcome.UNCERTAIN),
        (Forbidden("bot was blocked by the user"), SendOutcome.CONFIG),
        (BadRequest("Chat not found"), SendOutcome.CONFIG),
        (BadRequest("Can't parse entities"), SendOutcome.FAILED),
        (RuntimeError("weird"), SendOutcome.UNCERTAIN),
    ],
)
def test_classify_telegram_errors(error, outcome):
    assert classify_error(error).outcome == outcome


def test_retry_after_seconds():
    assert classify_error(RetryAfter(12)).retry_after == 12


def test_non_openrouter_key_refused_before_sending():
    from pydantic import SecretStr

    cfg = Config(llm_api_key=SecretStr("omni-local-key-1234567"))
    assert "not an OpenRouter key" in cfg.llm_key_problem()
    assert Config(llm_api_key=SecretStr("sk-or-v1-abc")).llm_key_problem() is None
    local = Config(llm_api_key=SecretStr("anything"), llm_base_url="http://localhost:1234/v1")
    assert local.llm_key_problem() is None
