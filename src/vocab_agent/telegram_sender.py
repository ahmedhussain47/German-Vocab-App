"""Send-only Telegram delivery (no polling, no webhooks), with conservative error handling."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from enum import StrEnum

import httpx
from telegram import Bot, ReplyParameters
from telegram.constants import ParseMode
from telegram.error import BadRequest, Forbidden, InvalidToken, NetworkError, RetryAfter, TimedOut

from vocab_agent.config import Config

logger = logging.getLogger(__name__)


class SendOutcome(StrEnum):
    OK = "ok"  # Telegram confirmed; message_id set
    RETRY = "retry"  # definitely not delivered; safe to retry the same item later
    UNCERTAIN = "uncertain"  # may have been delivered; never resend this item
    FAILED = "failed"  # Telegram rejected this message's content
    CONFIG = "config"  # bad token/chat id; do not consume items


@dataclass
class SendResult:
    outcome: SendOutcome
    message_id: int | None = None
    error: str = ""
    retry_after: float | None = None


_NOT_SENT_CAUSES = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


def classify_error(error: Exception) -> SendResult:
    """Map a python-telegram-bot exception to a delivery outcome."""
    name = type(error).__name__
    if isinstance(error, RetryAfter):
        ra = error.retry_after
        seconds = ra.total_seconds() if hasattr(ra, "total_seconds") else float(ra)
        return SendResult(SendOutcome.RETRY, error=f"{name}: flood control", retry_after=seconds)
    if isinstance(error, InvalidToken | Forbidden):
        return SendResult(SendOutcome.CONFIG, error=f"{name}: {error}")
    if isinstance(error, BadRequest):
        text = str(error).lower()
        if "chat not found" in text or "chat_id" in text:
            return SendResult(SendOutcome.CONFIG, error=f"{name}: {error}")
        return SendResult(SendOutcome.FAILED, error=f"{name}: {error}")
    if isinstance(error, NetworkError):  # includes TimedOut
        cause = error.__cause__
        if isinstance(cause, _NOT_SENT_CAUSES):
            return SendResult(SendOutcome.RETRY, error=f"{name}: connection not established")
        if isinstance(error, TimedOut) and "pool" in str(error).lower():
            return SendResult(SendOutcome.RETRY, error=f"{name}: pool timeout")
        return SendResult(SendOutcome.UNCERTAIN, error=f"{name}: {error}")
    return SendResult(SendOutcome.UNCERTAIN, error=f"{name}: {error}")


class TelegramSender:
    def __init__(self, config: Config):
        self._token = config.telegram_bot_token.get_secret_value()
        self.chat_id = config.telegram_chat_id

    def is_configured(self) -> bool:
        return bool(self._token and self.chat_id)

    def send_html(self, text: str) -> SendResult:
        if not self.is_configured():
            return SendResult(SendOutcome.CONFIG, error="Telegram token or chat id missing")
        try:
            return asyncio.run(self._send(text))
        except Exception as e:
            result = classify_error(e)
            logger.warning("Telegram send failed (%s): %s", result.outcome, result.error)
            return result

    async def _send(self, text: str) -> SendResult:
        async with Bot(self._token) as bot:
            message = await bot.send_message(
                chat_id=self.chat_id,
                text=text,
                parse_mode=ParseMode.HTML,
                disable_notification=False,
                link_preview_options=None,
                read_timeout=30,
                write_timeout=30,
                connect_timeout=15,
            )
        return SendResult(SendOutcome.OK, message_id=message.message_id)

    def send_voice(self, ogg: bytes, reply_to: int | None = None) -> SendResult:
        """Send an OGG/Opus voice note, as a reply to the word message when given."""
        if not self.is_configured():
            return SendResult(SendOutcome.CONFIG, error="Telegram token or chat id missing")
        try:
            return asyncio.run(self._send_voice(ogg, reply_to))
        except Exception as e:
            result = classify_error(e)
            logger.warning("Telegram voice send failed (%s): %s", result.outcome, result.error)
            return result

    async def _send_voice(self, ogg: bytes, reply_to: int | None) -> SendResult:
        async with Bot(self._token) as bot:
            message = await bot.send_voice(
                chat_id=self.chat_id,
                voice=ogg,
                filename="aussprache.ogg",
                reply_parameters=ReplyParameters(
                    message_id=reply_to, allow_sending_without_reply=True
                )
                if reply_to
                else None,
                disable_notification=True,  # the word message already notified
                read_timeout=30,
                write_timeout=60,
                connect_timeout=15,
            )
        return SendResult(SendOutcome.OK, message_id=message.message_id)

    def check(self) -> tuple[bool, str]:
        """Verify the token (getMe) without sending anything."""
        if not self.is_configured():
            return False, "TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing"

        async def _me() -> str:
            async with Bot(self._token) as bot:
                me = await bot.get_me()
                return me.username or "?"

        try:
            return True, f"bot @{asyncio.run(_me())}"
        except Exception as e:
            return False, type(e).__name__
