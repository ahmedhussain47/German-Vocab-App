"""Delivery slot computation, APScheduler wiring and the single-instance lock.

Slot rule (persistent, restart-safe, no catch-up bursts):
    next = max(now, window_start, last_delivery + interval)
    skipped to the next day's window start if the day's limit is reached or next > window_end.
Because only *one* job exists and it always computes from "now", missed slots during
downtime are skipped, never replayed.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import IO

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger

from vocab_agent.config import Config

logger = logging.getLogger(__name__)

DELIVERY_JOB = "deliver"
REFILL_JOB = "refill"
ALIGN_GRACE = timedelta(seconds=90)  # a job firing slightly late still counts as on-slot


def compute_next_slot(
    now: datetime,
    config: Config,
    delivered_on: Callable[[date], int],
    last_delivery: datetime | None,
    *,
    allow_immediate: bool = False,
    horizon_days: int = 14,
) -> datetime | None:
    """Return the next instant (aware, in config.tz) when a delivery may happen."""
    tz = config.tz
    now = now.astimezone(tz)
    interval = timedelta(minutes=config.notification_interval_minutes)
    for offset in range(horizon_days):
        day = now.date() + timedelta(days=offset)
        if delivered_on(day) >= config.daily_word_limit:
            continue
        start = datetime.combine(day, config.start_time, tzinfo=tz)
        end = datetime.combine(day, config.end_time, tzinfo=tz)
        candidate = max(start, now) if offset == 0 else start
        if last_delivery is not None:
            candidate = max(candidate, last_delivery.astimezone(tz) + interval)
        immediate_ok = config.send_first_immediately and allow_immediate
        if candidate > start and not immediate_ok and last_delivery_day(last_delivery, tz) != day:
            # Align to the regular grid (start + k * interval) when not sending immediately.
            k = max(0, math.ceil((candidate - start - ALIGN_GRACE) / interval))
            candidate = start + k * interval
        if candidate <= end:
            return candidate
    return None


def last_delivery_day(last: datetime | None, tz) -> date | None:
    return last.astimezone(tz).date() if last else None


class SingleInstanceLock:
    """Exclusive, OS-level lock on a file. Released automatically if the process dies."""

    def __init__(self, path: Path):
        self.path = path
        self._fh: IO | None = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.path.open("a+")
        try:
            if sys.platform == "win32":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        self._fh = fh
        return True

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            if sys.platform == "win32":
                import msvcrt

                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._fh.close()
            self._fh = None

    def is_held_elsewhere(self) -> bool:
        if self.acquire():
            self.release()
            return False
        return True

    def __enter__(self) -> SingleInstanceLock:
        if not self.acquire():
            msg = f"Another instance is already running (lock: {self.path})"
            raise RuntimeError(msg)
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class SchedulerManager:
    """Thin wrapper around a BlockingScheduler with one self-rescheduling delivery job."""

    def __init__(self, config: Config):
        self.config = config
        self.scheduler = BlockingScheduler(
            timezone=config.tz,
            job_defaults={"coalesce": True, "max_instances": 1, "misfire_grace_time": None},
        )

    def schedule_delivery(self, func: Callable[[], None], when: datetime) -> None:
        self.scheduler.add_job(
            func, DateTrigger(run_date=when), id=DELIVERY_JOB, replace_existing=True
        )
        logger.info("Next delivery scheduled for %s", when.strftime("%Y-%m-%d %H:%M:%S %Z"))

    def schedule_refill(self, func: Callable[[], None], minutes: int = 20) -> None:
        self.scheduler.add_job(
            func, IntervalTrigger(minutes=minutes), id=REFILL_JOB, replace_existing=True
        )

    def start(self) -> None:
        logger.info("Scheduler running (pid %s)", os.getpid())
        self.scheduler.start()

    def shutdown(self) -> None:
        if self.scheduler.running:
            self.scheduler.shutdown(wait=False)
