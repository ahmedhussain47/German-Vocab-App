"""The vocabulary service: queue refill, delivery and self-rescheduling."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from vocab_agent.config import Config
from vocab_agent.database import Database, utcnow
from vocab_agent.llm import GenerationJob, LLMClient, LLMError
from vocab_agent.models import DeliveryStatus, VocabularyItem, VocabularyRecord
from vocab_agent.patterns import (
    BY_KEY,
    CATEGORIES,
    PATTERN_JSON_SCHEMA,
    Category,
    build_pattern_messages,
    format_pack_groups,
    parse_bank,
    parse_pattern_items,
    zipf,
)
from vocab_agent.pronunciation import Pronouncer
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
SPECIAL_HEADER = "⭐ <b>Dein Prüfungswort</b>"
PATTERN_SLACK = timedelta(minutes=10)  # pack interval tolerance (rounds are 15 min apart)
PATTERN_MIN_NEW = 4
PATTERN_EXTRA = 5  # extra words asked for, since some are rejected
PATTERN_RESERVE_PACKS = 3  # packs kept ready ahead between sends
PATTERN_MAX_GENERATIONS = 2  # LLM batches per tick at most (each can take minutes)  # a batch with fewer new words means the pattern is used up
SPECIAL_MIN_GAP = timedelta(minutes=7)  # rounds are 15 min apart; tolerates an off-grid start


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
        pronouncer: Pronouncer | None = None,
    ):
        self.config = config
        self.db = db or Database(config.database_path)
        self._llm = llm
        self.telegram = telegram or TelegramSender(config)
        self.clock = clock
        self._refill_lock = threading.Lock()
        self._scheduler: SchedulerManager | None = None
        if pronouncer is None and config.pronunciation_voice:
            pronouncer = Pronouncer(config.pronunciation_voice)
        self.pronouncer = pronouncer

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
        if self.delivered_today() >= self.daily_limit_now():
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

        result = self.telegram.send_html(self._message_for(record))

        if result.outcome == SendOutcome.OK and result.message_id is not None:
            self.db.mark_delivered(record.vocabulary_id, result.message_id, self.clock())
            self._send_pronunciation(record, result.message_id)
            logger.info(
                "Delivered %r (message %s); %d/%d today",
                record.german,
                result.message_id,
                self.delivered_today(),
                self.daily_limit_now(),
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
        self.sync_special_words()
        today = self.delivered_today()
        limit = self.daily_limit_now()
        if not new_window or today >= limit:
            if review_hours:
                return self._review_tick(now)
            return TickResult("skipped", f"daily limit reached ({today})")
        special = self.special_mode()
        min_gap = SPECIAL_MIN_GAP if special else TICK_MIN_GAP
        last = self.db.last_delivery_time()
        if last is not None and now - last < min_gap:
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
        per_tick = self.config.special_words_per_tick if special else 1
        sent: list[str] = []
        for _ in range(per_tick):
            if sent and (
                not self.special_mode()
                or self.delivered_today() >= self.daily_limit_now()
                or self.db.next_pending() is None
            ):
                break
            result, record = self.deliver_next(before_send=before_send)
            if result.outcome != SendOutcome.OK:
                if sent:  # the first word went out; report it, retry the rest next tick
                    logger.warning("Second word not sent (%s): %s", result.outcome, result.error)
                    break
                return TickResult("error", f"not sent ({result.outcome}): {result.error}", 1)
            german = record.german if record else "?"
            sent.append(f"{german} (Telegram message {result.message_id})")
        return TickResult("sent", "; ".join(sent))

    # ---- the user's own word list --------------------------------------------
    def special_mode(self) -> bool:
        """True while some of the user's own words are still waiting to be sent."""
        return self.db.special_progress()[1] > 0

    def daily_limit_now(self) -> int:
        return (
            self.config.special_daily_limit if self.special_mode() else self.config.daily_word_limit
        )

    def sync_special_words(self) -> int:
        """Import the user's word file when it changed. Never raises; returns words added."""
        path = Path(self.config.special_words_file)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return 0
        except OSError as e:
            logger.warning("Cannot read %s: %s", path, e)
            return 0
        digest = hashlib.sha256(data).hexdigest()
        if self.db.get_state("special_words_sha256") == digest:
            return 0  # unchanged: no DB write, so idle runs stay commit-free
        try:
            raw = json.loads(data.decode("utf-8"))
            entries = raw["items"] if isinstance(raw, dict) else raw
        except (ValueError, KeyError, TypeError) as e:
            logger.warning("Ignoring %s: not valid JSON with an 'items' list (%s)", path, e)
            return 0
        items: list[tuple[VocabularyItem, int]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            fields = {k: v for k, v in entry.items() if k != "priority"}
            try:
                priority = max(1, int(entry.get("priority", 1)))
                items.append((VocabularyItem.model_validate(fields), priority))
            except (ValueError, TypeError) as e:
                logger.warning("Skipping word %r from %s: %s", entry.get("german"), path, e)
        added, raised = self.db.import_special(items)
        self.db.set_state("special_words_sha256", digest)
        logger.info(
            "Imported your word list: %d new, %d already queued moved to the front", added, raised
        )
        return added

    # ---- English -> German pattern packs ----------------------------------------
    def sync_pattern_bank(self) -> int:
        """Queue the researched word bank when it changed. Never raises; returns words added.

        Bank words are sent before AI-generated ones, so packs never wait for the free models.
        """
        path = Path(self.config.pattern_bank_file)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return 0
        except OSError as e:
            logger.warning("Cannot read %s: %s", path, e)
            return 0
        digest = hashlib.sha256(data).hexdigest()
        if self.db.get_state("pattern_bank_sha256") == digest:
            return 0  # unchanged: no DB write
        accepted, rejected = parse_bank(data.decode("utf-8"), self.config.pattern_min_zipf)
        for label, reason in rejected:
            logger.info("Word bank: skipped %r (%s)", label, reason)
        added = 0
        start = 0
        while start < len(accepted):  # one batch per run of same-pattern words, in file order
            key = accepted[start][0]
            end = start
            while end < len(accepted) and accepted[end][0] == key:
                end += 1
            words = [w for _k, w in accepted[start:end]]
            added += self.db.add_pattern_batch(key, words, "word-bank", limit=len(words))
            start = end
        self.db.set_state("pattern_bank_sha256", digest)
        logger.info(
            "Word bank: %d new words queued (%d skipped by checks, rest already known)",
            added,
            len(rejected),
        )
        return added

    def _pattern_progress(self) -> dict:
        raw = self.db.get_state("pattern_progress")
        try:
            data = json.loads(raw) if raw else {}
        except ValueError:
            data = {}
        return {
            "cursor": int(data.get("cursor", 0)),
            "rounds": dict(data.get("rounds", {})),
            "done": list(data.get("done", [])),
        }

    def _next_pattern_category(self, progress: dict) -> Category | None:
        n = len(CATEGORIES)
        for step in range(n):
            index = (progress["cursor"] + step) % n
            cat = CATEGORIES[index]
            if cat.key in progress["done"] or progress["rounds"].get(cat.key, 0) >= cat.rounds:
                continue
            progress["cursor"] = index + 1
            return cat
        return None

    def generate_pattern_batch(self) -> int:
        """Generate one pack for the next pattern (round-robin). Never raises; returns words added."""
        size = self.config.pattern_pack_size
        progress = self._pattern_progress()
        category = self._next_pattern_category(progress)
        if category is None:
            return 0  # every pattern is used up
        avoid = self.db.known_pattern_lemmas(category.key)
        job = GenerationJob(
            # Ask for extra words: the accuracy and everyday-word checks reject some.
            build=lambda json_only: build_pattern_messages(
                category, size + PATTERN_EXTRA, avoid, json_only
            ),
            schema=PATTERN_JSON_SCHEMA,
            parse=lambda data: parse_pattern_items(category, data, self.config.pattern_min_zipf),
            max_tokens=4000,
        )
        added = 0
        try:
            result = self.llm.run_job(job)
            for word, reason in result.rejected:
                logger.info("Pattern %s: discarded %r (%s)", category.key, word, reason)
            added = self.db.add_pattern_batch(category.key, result.items, result.model, size)
            progress["rounds"][category.key] = progress["rounds"].get(category.key, 0) + 1
            if added < PATTERN_MIN_NEW:
                progress["done"].append(category.key)
            logger.info(
                "Pattern %s: %d new words from %s (%d rejected)",
                category.key,
                added,
                result.model,
                len(result.rejected),
            )
        except LLMError as e:
            logger.warning("Pattern %s: generation failed: %s", category.key, e)
        except Exception:
            logger.exception("Pattern %s: unexpected error", category.key)
        self.db.set_state("pattern_progress", json.dumps(progress, sort_keys=True))
        return added

    def _pending_pattern_words(self) -> list[dict]:
        """Queued words; words too rare for the everyday rule (queued before it) are dropped."""
        words = self.db.pending_pattern_words()
        if self.config.pattern_min_zipf > 0:
            rare = [w for w in words if zipf(w["german"]) < self.config.pattern_min_zipf]
            if rare:
                self.db.set_pattern_status([w["id"] for w in rare], "dropped")
                words = [w for w in words if w not in rare]
        return words

    def _used_up(self) -> bool:
        return self._next_pattern_category(self._pattern_progress()) is None

    def pattern_tick(self, before_send: Callable[[], bool] | None = None) -> TickResult:
        """At most one pattern pack per PATTERN_PACK_INTERVAL_MINUTES inside the word window."""
        size = self.config.pattern_pack_size
        if size <= 0:
            return TickResult("skipped", "pattern packs are off")
        if self.preflight():
            return TickResult("skipped", "not configured (see the main tick)")
        now = self.now()
        if not self.config.in_pattern_hours(now.astimezone(self.config.tz).time()):
            return TickResult("skipped", f"pattern packs: outside window ({now:%H:%M %Z})")
        if self.db.recover_pattern_sends():
            logger.warning("Marked an interrupted pattern pack as uncertain (never resent)")
        self.sync_pattern_bank()
        last = self.db.last_pattern_pack_time()
        interval = timedelta(minutes=self.config.pattern_pack_interval_minutes)
        due = last is None or now - last >= interval - PATTERN_SLACK
        # A pack is only sent with `size` words. Keep that many queued ahead, filling up from
        # the next patterns when one runs short (a few generations per tick at most).
        # When due, only what this pack needs; between packs, build a reserve so a failing
        # free model never delays a pack.
        words = self._pending_pattern_words()
        target = size if due else size * PATTERN_RESERVE_PACKS
        for _ in range(PATTERN_MAX_GENERATIONS):
            if len(words) >= target or (self.generate_pattern_batch() == 0 and self._used_up()):
                break
            words = self._pending_pattern_words()
        if not due:
            minutes = (interval - (now - last)).total_seconds() / 60
            return TickResult("skipped", f"next pattern pack in about {minutes:.0f} min")
        if len(words) < size:
            return TickResult(
                "skipped", f"pattern pack waits for {size} words ({len(words)} ready so far)"
            )
        words = words[:size]
        groups: list[tuple[Category, list[dict]]] = []
        for w in words:
            key = w["category"]
            if not groups or groups[-1][1][-1]["category"] != key:
                groups.append((BY_KEY.get(key) or Category(key, key, ""), []))
            groups[-1][1].append(w)
        ids = [w["id"] for w in words]
        sent_before = self.db.pattern_sent_count()
        self.db.set_pattern_status(ids, "sending", self.clock())
        if before_send is not None and not before_send():
            self.db.release_pattern_claim(ids)
            return TickResult("error", "pattern pack: pre-send checkpoint failed", 1)
        result = self.telegram.send_html(format_pack_groups(groups, sent_before))
        if result.outcome == SendOutcome.OK:
            self.db.set_pattern_status(ids, "sent", self.clock(), result.message_id)
            return TickResult(
                "sent",
                f"pattern pack '{' + '.join(c.title for c, _ in groups)}': {len(words)} words "
                f"(Telegram message {result.message_id})",
            )
        if result.outcome in (SendOutcome.RETRY, SendOutcome.CONFIG):
            self.db.release_pattern_claim(ids)
        else:  # uncertain or rejected: never resend this pack
            self.db.set_pattern_status(ids, str(result.outcome))
        return TickResult("error", f"pattern pack not sent ({result.outcome}): {result.error}", 1)

    # ---- phone widget feed ------------------------------------------------------
    def widget_feed(self, limit: int = 40) -> dict:
        """Small, stable JSON of the latest delivered words for a phone widget.

        Deterministic (no "generated at" time), so it only changes when a word is sent.
        """
        tz = self.config.tz
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM vocabulary WHERE delivery_status = 'delivered' "
                "ORDER BY actual_delivery_timestamp DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        words = []
        for row in rows:
            record = self.db._row(row)
            item = record.to_item()
            when = record.actual_delivery_timestamp.astimezone(tz)
            hint_parts = []
            if item.plural:
                hint_parts.append(f"Pl. {item.plural}")
            if item.prepositions and item.cases:
                hint_parts.append(f"{item.prepositions} + {item.cases}")
            elif item.cases:
                hint_parts.append(f"+ {item.cases}")
            words.append(
                {
                    "word": item.display_headword(),
                    "meaning": item.meaning,
                    "example": item.example,
                    "translation": item.translation,
                    "hint": " · ".join(hint_parts),
                    "date": when.date().isoformat(),
                    "time": when.strftime("%H:%M"),
                    "exam": record.priority > 0,
                }
            )
        done, _pending, total = self.db.special_progress()
        today = self.now().date().isoformat()
        patterns = [
            {
                "word": f"{p['article']} {p['german']}" if p["article"] else p["german"],
                "english": p["english"],
                "meaning": p["meaning"],
                "example": p["example"],
                "translation": p.get("translation") or "",
                "pattern": BY_KEY[p["category"]].title if p["category"] in BY_KEY else "",
            }
            for p in self.db.recent_pattern_words(10)
        ]
        batches = [
            {
                "id": batch_id,
                "pattern": " + ".join(
                    dict.fromkeys(
                        BY_KEY[w["category"]].title if w["category"] in BY_KEY else w["category"]
                        for w in pack
                    )
                ),
                "words": [
                    [w["english"], f"{w['article']} {w['german']}" if w["article"] else w["german"]]
                    for w in pack
                ],
            }
            for batch_id, category, pack in self.db.sent_pattern_batches()
        ]
        return {
            "timezone": self.config.timezone,
            "today": sum(1 for w in words if w["date"] == today),
            "exam_list": {"done": done, "total": total},
            "words": words,
            "patterns": patterns,
            "batches": batches,
        }

    def write_widget_feed(self, path: Path) -> bool:
        """Write the widget feed only if it changed. Returns True when the file changed."""
        text = json.dumps(self.widget_feed(), ensure_ascii=False, indent=1) + "\n"
        try:
            if path.read_text(encoding="utf-8") == text:
                return False
        except FileNotFoundError:
            pass
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        return True

    def _send_pronunciation(self, record: VocabularyRecord, reply_to: int | None) -> None:
        """Follow the word with a voice note. Best effort: never affects delivery state."""
        if self.pronouncer is None:
            return
        try:
            ogg = self.pronouncer.ogg_for(record.to_item())
            if ogg is None:
                return
            result = self.telegram.send_voice(ogg, reply_to=reply_to)
            if result.outcome != SendOutcome.OK:
                logger.warning("Pronunciation for %r not sent: %s", record.german, result.error)
        except Exception:
            logger.exception("Pronunciation for %r failed", record.german)

    def _message_for(self, record: VocabularyRecord) -> str:
        body = record.to_item().to_telegram_html()
        if record.priority <= 0:
            return body
        delivered, _pending, total = self.db.special_progress()
        return f"{SPECIAL_HEADER} · {delivered + 1}/{total}\n\n{body}"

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
            self._send_pronunciation(record, result.message_id)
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
            self.sync_special_words()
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
