"""Tests for the one-shot `tick` run used by GitHub Actions."""

import hashlib
from datetime import UTC, datetime, time, timedelta
from pathlib import Path

import pytest

from tests.conftest import BERLIN, FakeTelegram, batch_json, make_agent, make_item, status_error
from vocab_agent.models import DeliveryStatus, VocabularyItem
from vocab_agent.telegram_sender import SendOutcome, SendResult


def fill(db, n, prefix="tick"):
    for i in range(n):
        db.add_item(VocabularyItem.model_validate(make_item(f"{prefix}{i}")), "m:free")


def at(agent, clock, *args):
    clock.set(datetime(*args, tzinfo=BERLIN))
    return agent.tick()


def test_outside_window_skips(config, db):
    fill(db, 50)
    agent, clock, _ = make_agent(config, db)
    for hm in [(7, 59), (17, 31), (23, 0), (3, 0)]:
        r = at(agent, clock, 2026, 3, 10, *hm)
        assert (r.action, r.exit_code) == ("skipped", 0)
        assert "outside window" in r.reason
    assert agent.telegram.sent == []


def test_window_edges_inclusive(config, db):
    fill(db, 50)
    agent, clock, _ = make_agent(config, db)
    assert at(agent, clock, 2026, 3, 10, 8, 0).action == "sent"
    assert at(agent, clock, 2026, 3, 10, 17, 30).action == "sent"


def test_daily_limit_reached_skips(config, db):
    cfg = config.model_copy(update={"daily_word_limit": 2})
    fill(db, 50)
    agent, clock, _ = make_agent(cfg, db)
    assert at(agent, clock, 2026, 3, 10, 9, 0).action == "sent"
    assert at(agent, clock, 2026, 3, 10, 9, 30).action == "sent"
    r = at(agent, clock, 2026, 3, 10, 10, 0)
    assert r.action == "skipped" and "daily limit" in r.reason
    assert len(agent.telegram.sent) == 2
    # New Berlin day resets the count.
    assert at(agent, clock, 2026, 3, 11, 8, 7).action == "sent"


def test_last_send_under_25_minutes_skips(config, db):
    fill(db, 50)
    agent, clock, _ = make_agent(config, db)
    assert at(agent, clock, 2026, 3, 10, 9, 7).action == "sent"
    r = at(agent, clock, 2026, 3, 10, 9, 31)  # 24 min later (e.g. delayed cron + next run)
    assert r.action == "skipped" and "min ago" in r.reason
    assert at(agent, clock, 2026, 3, 10, 9, 32).action == "sent"  # 25 min later
    assert len(agent.telegram.sent) == 2


def test_normal_case_sends_exactly_one(config, db):
    fill(db, 50)
    agent, clock, _ = make_agent(config, db)
    r = at(agent, clock, 2026, 3, 10, 12, 7)
    assert (r.action, r.exit_code) == ("sent", 0)
    assert len(agent.telegram.sent) == 1
    assert agent.delivered_today() == 1


def test_refills_when_queue_low(config, db):
    fill(db, 1)
    agent, clock, fake = make_agent(config, db, [batch_json("neu1", "neu2"), batch_json("neu3")])
    assert at(agent, clock, 2026, 3, 10, 12, 7).action == "sent"
    assert len(fake.calls) == 2  # bounded refill per tick
    assert len(agent.telegram.sent) == 1


@pytest.mark.parametrize(
    "day",
    [(2026, 3, 29), (2026, 10, 25)],  # last Sundays of March and October 2026
)
def test_dst_boundary_days(config, db, day):
    fill(db, 50)
    agent, clock, _ = make_agent(config, db)
    # 07:30 local is outside the window; 08:07 local is inside, whatever the UTC offset.
    assert at(agent, clock, *day, 7, 30).action == "skipped"
    assert at(agent, clock, *day, 8, 7).action == "sent"
    offset = datetime(*day, 8, 7, tzinfo=BERLIN).utcoffset()
    assert offset == (timedelta(hours=2) if day[1] == 3 else timedelta(hours=1))
    # Running every 30 minutes through the day yields exactly the daily limit or fewer.
    t = datetime(*day, 8, 37, tzinfo=BERLIN)
    while t.time() <= time(17, 30):
        clock.set(t)
        agent.tick()
        t += timedelta(minutes=30)
    assert agent.delivered_today() == len(agent.telegram.sent) <= config.daily_word_limit
    assert len(agent.telegram.sent) == 19  # 08:07 ... 17:07


def test_utc_runner_clock_is_converted(config, db):
    """The runner's clock is UTC; 07:07 UTC is 08:07 Berlin in winter."""
    fill(db, 50)
    agent, clock, _ = make_agent(config, db)
    clock.set(datetime(2026, 1, 15, 7, 7, tzinfo=UTC))
    assert agent.tick().action == "sent"
    clock.set(datetime(2026, 7, 15, 5, 7, tzinfo=UTC))  # 07:07 Berlin in summer
    assert agent.tick().action == "skipped"


def test_empty_queue_openrouter_down_clean_exit(config, db):
    agent, clock, _ = make_agent(config, db, [status_error(503)] * 20)
    r = at(agent, clock, 2026, 3, 10, 12, 7)
    assert (r.action, r.exit_code) == ("skipped", 0)
    assert r.reason == "queue empty"
    assert agent.telegram.sent == []


def test_openrouter_down_still_sends_from_queue(config, db):
    fill(db, 3)
    agent, clock, _ = make_agent(config, db, [status_error(429, headers={"retry-after": "9999"})])
    assert at(agent, clock, 2026, 3, 10, 12, 7).action == "sent"


def test_telegram_failure_not_recorded_as_delivered(config, db):
    fill(db, 50)
    tg = FakeTelegram([SendResult(SendOutcome.RETRY, error="NetworkError: connection refused")])
    agent, clock, _ = make_agent(config, db, telegram=tg)
    r = at(agent, clock, 2026, 3, 10, 12, 7)
    assert r.action == "error" and r.exit_code == 1
    assert agent.delivered_today() == 0
    assert db.queue_stats(clock.dt.date(), BERLIN).delivered_total == 0


def test_telegram_uncertain_is_error_and_never_resent(config, db):
    fill(db, 50)
    tg = FakeTelegram([SendResult(SendOutcome.UNCERTAIN, error="TimedOut")])
    agent, clock, _ = make_agent(config, db, telegram=tg)
    assert at(agent, clock, 2026, 3, 10, 12, 7).exit_code == 1
    assert agent.delivered_today() == 0
    # The next run 30 min later sends a different item.
    at(agent, clock, 2026, 3, 10, 12, 37)
    assert tg.sent[0] != tg.sent[1]


def test_preflight_failure_is_error(config, db):
    agent, clock, _ = make_agent(config, db)
    agent.config = config.model_copy(update={"llm_model": "openai/gpt-5"})
    r = at(agent, clock, 2026, 3, 10, 12, 7)
    assert (r.action, r.exit_code) == ("error", 2)


# ---- write-ahead checkpoint ------------------------------------------------
def test_failed_checkpoint_sends_nothing(config, db):
    fill(db, 5)
    agent, clock, _ = make_agent(config, db)
    clock.set(datetime(2026, 3, 10, 12, 7, tzinfo=BERLIN))
    r = agent.tick(before_send=lambda: False)
    assert r.exit_code == 1
    assert agent.telegram.sent == []
    assert db.next_pending().delivery_status == DeliveryStatus.PENDING


def test_checkpoint_sees_claimed_state(config, db):
    """The checkpoint persists the item as 'sending' with a timestamp, before Telegram is called."""
    fill(db, 5)
    agent, clock, _ = make_agent(config, db)
    seen = {}

    def checkpoint():
        rec = db.next_pending()
        seen["next_pending"] = rec.german if rec else None
        seen["sent_so_far"] = len(agent.telegram.sent)
        seen["last"] = db.last_delivery_time()
        return True

    clock.set(datetime(2026, 3, 10, 12, 7, tzinfo=BERLIN))
    assert agent.tick(before_send=checkpoint).action == "sent"
    assert seen["sent_so_far"] == 0
    assert seen["next_pending"] == "tick1"  # tick0 is claimed, no longer pending


def test_lost_post_send_push_never_duplicates(config, db):
    """Simulate: pre-send state pushed, send OK, final push lost. Next run must not resend."""
    fill(db, 5)
    agent, clock, _ = make_agent(config, db)
    snapshot = {}

    def checkpoint():
        snapshot["bytes"] = Path(db.db_path).read_bytes()  # what reached the remote
        return True

    clock.set(datetime(2026, 3, 10, 12, 7, tzinfo=BERLIN))
    agent.tick(before_send=checkpoint)
    db.flush()
    Path(db.db_path).write_bytes(snapshot["bytes"])  # next run checks out the pre-send state
    for suffix in ("-wal", "-shm"):
        Path(str(db.db_path) + suffix).unlink(missing_ok=True)

    clock.set(datetime(2026, 3, 10, 12, 22, tzinfo=BERLIN))
    r = agent.tick()
    assert r.action == "skipped" and "min ago" in r.reason  # spacing honoured
    stats = db.queue_stats(clock.dt.date(), BERLIN)
    assert stats.uncertain == 1  # the possibly-delivered item will never be resent
    clock.set(datetime(2026, 3, 10, 12, 37, tzinfo=BERLIN))
    assert agent.tick().action == "sent"
    assert agent.telegram.sent[0] != agent.telegram.sent[1]


def test_skip_leaves_database_file_unchanged(config, db):
    """No-op runs must not modify the DB, so the workflow makes no commit."""
    fill(db, 50)
    agent, clock, _ = make_agent(config, db)
    db.flush()
    before = hashlib.sha256(Path(db.db_path).read_bytes()).hexdigest()
    at(agent, clock, 2026, 3, 10, 6, 0)  # outside window
    at(agent, clock, 2026, 3, 10, 9, 0)  # sends
    db.flush()
    mid = hashlib.sha256(Path(db.db_path).read_bytes()).hexdigest()
    assert mid != before
    at(agent, clock, 2026, 3, 10, 9, 10)  # spacing skip
    at(agent, clock, 2026, 3, 10, 20, 0)  # outside window
    type(db)(db.db_path)  # re-open runs migrations
    db.flush()
    assert hashlib.sha256(Path(db.db_path).read_bytes()).hexdigest() == mid


def test_widget_feed_lists_latest_words_and_only_changes_on_send(config, db, tmp_path):
    import json as _json

    fill(db, 5)
    agent, clock, _ = make_agent(config, db)
    feed = tmp_path / "widget.json"
    at(agent, clock, 2026, 3, 10, 9, 7)
    assert agent.write_widget_feed(feed) is True
    data = _json.loads(feed.read_text(encoding="utf-8"))
    assert data["today"] == 1
    w = data["words"][0]
    assert w["word"] == "tick0" and w["time"] == "09:07" and w["exam"] is False
    assert {"meaning", "example", "translation", "hint", "date"} <= w.keys()
    at(agent, clock, 2026, 3, 10, 9, 20)  # skipped tick
    assert agent.write_widget_feed(feed) is False  # unchanged: no commit
    at(agent, clock, 2026, 3, 10, 9, 37)
    assert agent.write_widget_feed(feed) is True
    assert _json.loads(feed.read_text(encoding="utf-8"))["words"][0]["word"] == "tick1"
