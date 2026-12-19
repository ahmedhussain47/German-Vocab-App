"""The vocabulary service: queue refill, delivery and self-rescheduling."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from vocab_agent.config import Config
from vocab_agent.database import Database, utcnow
from vocab_agent.llm import LLMClient, LLMError
from vocab_agent.models import DeliveryStatus, VocabularyRecord
from vocab_agent.scheduler import SchedulerManager, SingleInstanceLock, compute_next_slot
from vocab_agent.telegram_sender import SendOutcome, SendResult, TelegramSender

logger = logging.getLogger(__name__)

RETRY_DELAY = timedelta(minutes=5)
CONFIG_RETRY_DELAY = timedelta(minutes=30)
DUE_TOLERANCE = timedelta(seconds=5)
MAX_REQUESTS_PER_REFILL = 3
TICK_MIN_GAP = timedelta(minutes=25)  # absorbs cron jitter, prevents double sends
TICK_MAX_REFILL_REQUESTS = 2  # keep each scheduled run short
REVIEW_GAP_SLACK = timedelta(minutes=5)  # review gap = REVIEW_INTERVAL_MINUTES minus this
REVIEW_HEADER = "🔁 <b>Wiederholung</b>"


@dataclass
class TickResult:
    action: str  # "sent", "skipped", "error"
    reason: str
    exit_code: int = 0


class VocabularyAgent:
    def __init__(
        self,
        config: Config,
        db: Database | None = None,
        llm: LLMClient | None = None,
        telegram: TelegramSender | None = None,
        clock: Callable[[], datetime] = utcnow,
    ):
        self.config = config
        self.db = db or Database(config.database_path)
        self._llm = llm
        self.telegram = telegram or TelegramSender(config)
        self.clock = clock
        self._refill_lock = threading.Lock()
        self._scheduler: SchedulerManager | None = None

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = LLMClient(self.config)
        return self._llm

    def now(self) -> datetime:
        return self.clock().astimezone(self.config.tz)

    # ---- queue -----------------------------------------------------------
    def refill_queue(
        self, *, max_requests: int = MAX_REQUESTS_PER_REFILL, force: bool = False
    ) -> int:
        """Top the queue up to the threshold in batches. Never raises; returns items added."""
        if not self._refill_lock.acquire(blocking=False):
            return 0
        added_total = 0
        try:
            for _ in range(max_requests):
                pending = self.db.queue_stats(self.now().date(), self.config.tz).pending
                if pending >= self.config.queue_refill_threshold and not force:
                    break
                force = False
                try:
                    result = self.llm.generate(
                        self.config.llm_batch_size, self.db.recent_lemmas(400)
                    )
                except LLMError as e:
                    logger.warning("Queue refill stopped: %s (queue has %d items)", e, pending)
                    break
                except Exception:
                    logger.exception("Unexpected error during refill (queue has %d items)", pending)
                    break
                added = 0
                for item in result.items:
                    if self.db.add_item(item, result.model or self.config.llm_model):
                        added += 1
                    else:
                        logger.info("Skipped already-known lemma %r", item.lemma)
                added_total += added
                logger.info(
                    "Model %s generated %d valid items (%d rejected, mode=%s); %d new queued",
                    result.model,
                    len(result.items),
                    len(result.rejected),
                    result.mode,
                    added,
                )
                if added == 0:
                    break
        finally:
            self._refill_lock.release()
        return added_total

    # ---- delivery ----------------------------------------------------------
    def next_slot(self, *, allow_immediate: bool = False) -> datetime | None:
        return compute_next_slot(
            self.now(),
            self.config,
            lambda d: self.db.delivered_count_on(d, self.config.tz),
            self.db.last_delivery_time(),
            allow_immediate=allow_immediate,
        )

    def delivered_today(self) -> int:
        return self.db.delivered_count_on(self.now().date(), self.config.tz)

    def deliver_next(
        self, before_send: Callable[[], bool] | None = None
    ) -> tuple[SendResult, VocabularyRecord | None]:
        """Send the next queued item now (no window/spacing check; daily limit enforced).

        `before_send` runs after the item is claimed and stamped, right before the Telegram
        call. If it returns False the claim is released and nothing is sent (used to persist a
        write-ahead record of the attempt before sending).
        """
        if self.delivered_today() >= self.config.daily_word_limit:
            return SendResult(SendOutcome.RETRY, error="daily limit reached"), None
        if not self.telegram.is_configured():
            return SendResult(SendOutcome.CONFIG, error="Telegram not configured"), None
        record = self.db.next_pending()
        if record is None:
            self.refill_queue(max_requests=1)
            record = self.db.next_pending()
            if record is None:
                return SendResult(SendOutcome.RETRY, error="queue empty"), None
        if not self.db.claim(record.vocabulary_id):
            return SendResult(SendOutcome.RETRY, error="item claimed by another process"), None
        self.db.mark_scheduled(record.vocabulary_id, self.clock())
        if before_send is not None and not before_send():
            self.db.release_claim(record.vocabulary_id, "pre-send checkpoint failed")
            return SendResult(SendOutcome.RETRY, error="pre-send checkpoint failed"), record

        result = self.telegram.send_html(record.to_item().to_telegram_html())

        if result.outcome == SendOutcome.OK and result.message_id is not None:
            self.db.mark_delivered(record.vocabulary_id, result.message_id, self.clock())
            logger.info(
                "Delivered %r (message %s); %d/%d today",
                record.german,
                result.message_id,
                self.delivered_today(),
                self.config.daily_word_limit,
            )
        elif result.outcome in (SendOutcome.RETRY, SendOutcome.CONFIG):
            self.db.release_claim(record.vocabulary_id, result.error)
        elif result.outcome == SendOutcome.UNCERTAIN:
            self.db.mark_status(record.vocabulary_id, DeliveryStatus.UNCERTAIN, result.error)
            logger.warning("Delivery of %r is uncertain; it will not be resent", record.german)
        else:
            self.db.mark_status(record.vocabulary_id, DeliveryStatus.FAILED, result.error)
        return result, record

    def delivery_job(self, *, allow_immediate: bool = False) -> datetime | None:
        """Scheduled job: deliver if due, then schedule the next run. Returns next run time."""
        retry_at: datetime | None = None
        try:
            slot = self.next_slot(allow_immediate=allow_immediate)
            if slot is not None and slot <= self.now() + DUE_TOLERANCE:
                result, _ = self.deliver_next()
                if result.outcome == SendOutcome.CONFIG:
                    logger.error("Telegram configuration problem: %s", result.error)
                    retry_at = self.now() + CONFIG_RETRY_DELAY
                elif result.outcome == SendOutcome.RETRY:
                    delay = RETRY_DELAY
                    if result.retry_after:
                        delay = max(delay, timedelta(seconds=result.retry_after))
                    retry_at = self.now() + delay
                elif result.outcome == SendOutcome.FAILED:
                    retry_at = self.now() + timedelta(minutes=1)
                if self.db.queue_stats(self.now().date(), self.config.tz).pending < (
                    self.config.queue_refill_threshold
                ):
                    threading.Thread(target=self.refill_queue, daemon=True).start()
        except Exception:
            logger.exception("Delivery job failed")
            retry_at = self.now() + RETRY_DELAY
        return self._reschedule(retry_at)

    def _reschedule(self, retry_at: datetime | None) -> datetime | None:
        if retry_at is not None:
            nxt = self.next_slot(allow_immediate=True)
            when = max(nxt, retry_at) if nxt else None
            immediate_next = True
        else:
            when = self.next_slot()
            immediate_next = False
        self.db.set_state("next_delivery_at", when.isoformat() if when else None)
        if self._scheduler is not None and when is not None:
            self._scheduler.schedule_delivery(
                lambda: self.delivery_job(allow_immediate=immediate_next), when
            )
        return when

    # ---- one-shot run (GitHub Actions) ---------------------------------------
    def in_window(self, now: datetime) -> bool:
        t = now.astimezone(self.config.tz).time()
        return self.config.start_time <= t <= self.config.end_time

    def tick(self, before_send: Callable[[], bool] | None = None) -> TickResult:
        """At most one delivery, then return. Skips are exit code 0; real errors are non-zero."""
        problems = self.preflight()
        if problems:
            return TickResult("error", "; ".join(problems), 2)
        now = self.now()
        new_window = self.in_window(now)
        review_hours = self.config.in_review_hours(now.astimezone(self.config.tz).time())
        if not new_window and not review_hours:
            return TickResult("skipped", f"outside window ({now:%H:%M %Z})")
        recovered = self.db.recover_interrupted_sends()
        if recovered:
            logger.warning("Marked %d interrupted send(s) as uncertain (never resent)", recovered)
        today = self.delivered_today()
        if not new_window or today >= self.config.daily_word_limit:
            if review_hours:
                return self._review_tick(now)
            return TickResult("skipped", f"daily limit reached ({today})")
        last = self.db.last_delivery_time()
        if last is not None and now - last < TICK_MIN_GAP:
            minutes = (now - last).total_seconds() / 60
            return TickResult("skipped", f"last send {minutes:.0f} min ago")
        if (
            self.db.queue_stats(now.date(), self.config.tz).pending
            < self.config.queue_refill_threshold
        ):
            self.refill_queue(max_requests=TICK_MAX_REFILL_REQUESTS)  # never raises
        if self.db.next_pending() is None:
            logger.warning("Queue is empty and generation failed; nothing to send")
            return TickResult("skipped", "queue empty")
        result, record = self.deliver_next(before_send=before_send)
        if result.outcome == SendOutcome.OK:
            german = record.german if record else "?"
            return TickResult("sent", f"{german} (Telegram message {result.message_id})")
        return TickResult("error", f"not sent ({result.outcome}): {result.error}", 1)

    def _review_tick(self, now: datetime) -> TickResult:
        """Repeat one already delivered word (after today's new words are done)."""
        times = [t for t in (self.db.last_delivery_time(), self.db.last_review_time()) if t]
        gap = timedelta(minutes=self.config.review_interval_minutes) - REVIEW_GAP_SLACK
        if times and now - max(times) < max(gap, timedelta(minutes=1)):
            minutes = (now - max(times)).total_seconds() / 60
            return TickResult("skipped", f"last message {minutes:.0f} min ago (review)")
        if not self.telegram.is_configured():
            return TickResult("error", "Telegram not configured", 2)
        record = self.db.pick_review_word(now.astimezone(self.config.tz).date(), self.config.tz)
        if record is None:
            return TickResult("skipped", "nothing to review yet")
        text = f"{REVIEW_HEADER}\n\n{record.to_item().to_telegram_html()}"
        result = self.telegram.send_html(text)
        if result.outcome == SendOutcome.OK:
            self.db.add_review(record.vocabulary_id, self.clock(), result.message_id, "delivered")
            logger.info("Reviewed %r (message %s)", record.german, result.message_id)
            return TickResult(
                "sent", f"review: {record.german} (Telegram message {result.message_id})"
            )
        if result.outcome == SendOutcome.UNCERTAIN:
            # May have arrived: record it so the spacing holds; a review is never retried.
            self.db.add_review(record.vocabulary_id, self.clock(), None, "uncertain")
        code = 2 if result.outcome == SendOutcome.CONFIG else 1
        return TickResult("error", f"review not sent ({result.outcome}): {result.error}", code)

    # ---- service -----------------------------------------------------------
    def preflight(self) -> list[str]:
        """Return a list of blocking problems (empty when ready to run)."""
        problems = [f"{k} is not set" for k in self.config.missing_telegram()]
        problems += [f"{k} is not set" for k in self.config.missing_llm()]
        if key_problem := self.config.llm_key_problem():
            problems.append(key_problem)
        try:
            self.config.check_free_model_guard()
        except ValueError as e:
            problems.append(str(e))
        return problems

    def run(self) -> None:
        lock = SingleInstanceLock(self.config.lock_file)
        with lock:
            recovered = self.db.recover_interrupted_sends()
            if recovered:
                logger.warning("Marked %d interrupted send(s) as uncertain", recovered)
            stats = self.db.queue_stats(self.now().date(), self.config.tz)
            logger.info(
                "Starting: %d queued, %d/%d delivered today, models %s",
                stats.pending,
                stats.delivered_today,
                self.config.daily_word_limit,
                " > ".join(self.config.model_chain),
            )
            if stats.pending < self.config.queue_refill_threshold:
                self.refill_queue()
            self._scheduler = SchedulerManager(self.config)
            self._scheduler.schedule_refill(self.refill_queue)
            first = self.next_slot(allow_immediate=True)
            self.db.set_state("next_delivery_at", first.isoformat() if first else None)
            self.db.set_state("service_started_at", self.clock().isoformat())
            if first is not None:
                self._scheduler.schedule_delivery(
                    lambda: self.delivery_job(allow_immediate=True), first
                )
            try:
                self._scheduler.start()
            except (KeyboardInterrupt, SystemExit):
                logger.info("Stopping")
            finally:
                self._scheduler.shutdown()
                self.db.set_state("next_delivery_at", None)
