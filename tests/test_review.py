"""Evening repetition: after today's new words, repeat them every 15 minutes until midnight."""

import itertools
from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from tests.conftest import BERLIN, FakeTelegram, make_agent, make_item
from vocab_agent.agent import REVIEW_HEADER
from vocab_agent.config import Config
from vocab_agent.models import VocabularyItem
from vocab_agent.telegram_sender import SendOutcome, SendResult


def fill(db, n, prefix="wort"):
    for i in range(n):
        db.add_item(VocabularyItem.model_validate(make_item(f"{prefix}{i}")), "m:free")


@pytest.fixture
def rcfg(config):
    return config.model_copy(
        update={"daily_end_time": "17:40", "review_end_time": "00:00", "daily_word_limit": 20}
    )


def at(agent, clock, h, m, day=10):
    clock.set(datetime(2026, 3, day, h, m, tzinfo=BERLIN))
    return agent.tick()


def run_day(agent, clock, day=10, start=(8, 7), end=(23, 59)):
    """Simulate the GitHub cron (every 15 minutes at :07/:22/:37/:52) over one Berlin day."""
    t = datetime(2026, 3, day, *start, tzinfo=BERLIN)
    stop = datetime(2026, 3, day, *end, tzinfo=BERLIN)
    results = []
    while t <= stop:
        clock.set(t)
        results.append((t, agent.tick()))
        t += timedelta(minutes=15)
    return results


def test_full_day_20_new_words_then_reviews_every_15_minutes_until_midnight(rcfg, db):
    fill(db, 50)
    agent, clock, _ = make_agent(rcfg, db)
    results = run_day(agent, clock)
    sent = [(t, r) for t, r in results if r.action == "sent"]
    new = [(t, r) for t, r in sent if not r.reason.startswith("review")]
    reviews = [(t, r) for t, r in sent if r.reason.startswith("review")]
    assert len(new) == 20
    assert new[0][0].strftime("%H:%M") == "08:07"
    assert new[-1][0].strftime("%H:%M") == "17:37"
    assert reviews[0][0].strftime("%H:%M") == "17:52"
    assert reviews[-1][0].strftime("%H:%M") == "23:52"
    gaps = {(b[0] - a[0]) for a, b in itertools.pairwise(reviews)}
    assert gaps == {timedelta(minutes=15)}
    assert len(reviews) == 25
    assert all(r.exit_code == 0 for _, r in results)


def test_13_new_words_every_30_minutes_then_reviews_rest_of_the_day(rcfg, db):
    cfg = rcfg.model_copy(update={"daily_word_limit": 13, "daily_end_time": "14:10"})
    fill(db, 50)
    agent, clock, _ = make_agent(cfg, db)
    results = run_day(agent, clock)
    sent = [(t, r) for t, r in results if r.action == "sent"]
    new = [t for t, r in sent if not r.reason.startswith("review")]
    reviews = [t for t, r in sent if r.reason.startswith("review")]
    assert len(new) == 13
    assert {b - a for a, b in itertools.pairwise(new)} == {timedelta(minutes=30)}
    assert (new[0].strftime("%H:%M"), new[-1].strftime("%H:%M")) == ("08:07", "14:07")
    assert reviews[0].strftime("%H:%M") == "14:22"
    assert reviews[-1].strftime("%H:%M") == "23:52"
    assert {b - a for a, b in itertools.pairwise(reviews)} == {timedelta(minutes=15)}
    assert len(reviews) == 39


def test_reviews_cover_every_word_of_today_before_repeating_any(rcfg, db):
    fill(db, 50)
    agent, clock, _ = make_agent(rcfg, db)
    run_day(agent, clock)
    review_texts = [t for t in agent.telegram.sent if t.startswith(REVIEW_HEADER)]
    first_round = review_texts[:20]
    words = {t.split("<b>")[2].split("</b>")[0] for t in first_round}
    assert len(words) == 20  # every one of today's 20 words once
    assert review_texts[20] == first_round[0]  # then starts again with the oldest


def test_reviews_only_use_words_already_delivered(rcfg, db):
    fill(db, 50)
    agent, clock, _ = make_agent(rcfg, db)
    run_day(agent, clock)
    delivered = {t for t in agent.telegram.sent if not t.startswith(REVIEW_HEADER)}
    for text in agent.telegram.sent:
        if text.startswith(REVIEW_HEADER):
            assert text.split("\n\n", 1)[1] in delivered


def test_reviews_do_not_count_toward_daily_limit_or_consume_queue(rcfg, db):
    fill(db, 50)
    agent, clock, _ = make_agent(rcfg, db)
    run_day(agent, clock)
    assert agent.delivered_today() == 20
    assert db.queue_stats(clock().date(), BERLIN).pending == 30
    assert db.review_count_on(clock().astimezone(BERLIN).date(), BERLIN) == 25


def test_new_day_starts_with_new_words_again(rcfg, db):
    fill(db, 50)
    agent, clock, _ = make_agent(rcfg, db)
    run_day(agent, clock)
    r = at(agent, clock, 8, 7, day=11)
    assert r.action == "sent" and not r.reason.startswith("review")


def test_no_reviews_before_window_or_after_midnight(rcfg, db):
    fill(db, 50)
    agent, clock, _ = make_agent(rcfg, db)
    run_day(agent, clock)
    for h, m in [(0, 7), (3, 0), (7, 52)]:
        r = at(agent, clock, h, m, day=11)
        assert r.action == "skipped" and "outside window" in r.reason


def test_review_gap_holds_with_jittery_cron(rcfg, db):
    fill(db, 50)
    agent, clock, _ = make_agent(rcfg, db)
    run_day(agent, clock, end=(17, 52))
    assert at(agent, clock, 18, 0).action == "skipped"  # 8 min after the last review
    assert at(agent, clock, 18, 2).action == "sent"  # 10 min: within cron jitter tolerance


def test_after_window_with_fewer_than_20_words_reviews_start_anyway(rcfg, db):
    fill(db, 3)  # queue ran dry (all models down)
    agent, clock, fake = make_agent(rcfg, db)
    fake.chat.completions.responses = []
    agent.refill_queue = lambda **_kw: 0
    for h, m in [(8, 7), (8, 37), (9, 7)]:
        assert at(agent, clock, h, m).action == "sent"
    assert at(agent, clock, 9, 37).reason == "queue empty"
    r = at(agent, clock, 17, 52)
    assert r.action == "sent" and r.reason.startswith("review")


def test_nothing_delivered_today_reviews_recent_days(rcfg, db):
    fill(db, 50)
    agent, clock, _ = make_agent(rcfg, db)
    run_day(agent, clock, end=(9, 0))  # 2 words on day 10 (08:07, 08:37)
    agent.refill_queue = lambda **_kw: 0
    db_items = db.queue_stats(clock().date(), BERLIN).pending
    assert db_items == 48
    # Day 11: queue unusable, so no new words; reviews use day 10's words.
    with db.connect() as conn:
        conn.execute(
            "UPDATE vocabulary SET delivery_status = 'failed' WHERE delivery_status = 'pending'"
        )
    r = at(agent, clock, 18, 7, day=11)
    assert r.action == "sent" and r.reason.startswith("review: wort0")


def test_nothing_to_review_skips_cleanly(rcfg, db):
    agent, clock, _ = make_agent(rcfg, db)
    agent.refill_queue = lambda **_kw: 0
    r = at(agent, clock, 18, 7)
    assert (r.action, r.exit_code) == ("skipped", 0)
    assert r.reason == "nothing to review yet"


def test_reviews_disabled_by_default(config, db):
    fill(db, 50)
    cfg = config.model_copy(update={"daily_word_limit": 2})
    agent, clock, _ = make_agent(cfg, db)
    at(agent, clock, 9, 0)
    at(agent, clock, 9, 30)
    r = at(agent, clock, 10, 0)
    assert r.action == "skipped" and "daily limit" in r.reason
    assert at(agent, clock, 18, 0).reason.startswith("outside window")


def test_review_telegram_retry_records_nothing(rcfg, db):
    fill(db, 50)
    tg = FakeTelegram()
    agent, clock, _ = make_agent(rcfg, db, telegram=tg)
    run_day(agent, clock, end=(17, 37))
    tg.outcomes = [SendResult(SendOutcome.RETRY, error="network down")]
    r = at(agent, clock, 17, 52)
    assert r.action == "error" and r.exit_code == 1
    assert db.last_review_time() is None
    assert at(agent, clock, 18, 7).action == "sent"  # next run tries again


def test_review_uncertain_is_recorded_for_spacing(rcfg, db):
    fill(db, 50)
    tg = FakeTelegram()
    agent, clock, _ = make_agent(rcfg, db, telegram=tg)
    run_day(agent, clock, end=(17, 37))
    tg.outcomes = [SendResult(SendOutcome.UNCERTAIN, error="timed out")]
    assert at(agent, clock, 17, 52).action == "error"
    assert at(agent, clock, 17, 59).action == "skipped"  # spacing kept after uncertain send


def test_review_skip_leaves_db_unchanged(rcfg, db, tmp_path):
    import hashlib
    from pathlib import Path

    fill(db, 50)
    agent, clock, _ = make_agent(rcfg, db)
    run_day(agent, clock, end=(17, 52))
    db.flush()
    before = hashlib.sha256(Path(rcfg.database_path).read_bytes()).hexdigest()
    assert at(agent, clock, 17, 55).action == "skipped"
    db.flush()
    assert hashlib.sha256(Path(rcfg.database_path).read_bytes()).hexdigest() == before


# ---- config -------------------------------------------------------------------
@pytest.mark.parametrize("value", ["00:00", "24:00"])
def test_midnight_spellings(value):
    cfg = Config(review_end_time=value)
    assert cfg.review_enabled and cfg.review_end is None


def test_review_end_before_window_end_rejected():
    with pytest.raises(ValidationError, match="REVIEW_END_TIME"):
        Config(daily_end_time="17:40", review_end_time="17:00")


def test_review_end_bad_format_rejected():
    with pytest.raises(ValidationError):
        Config(review_end_time="11pm")


def test_load_config_reads_review_settings(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("REVIEW_END_TIME=00:00\nREVIEW_INTERVAL_MINUTES=20\n", encoding="utf-8")
    for var in ("REVIEW_END_TIME", "REVIEW_INTERVAL_MINUTES"):
        monkeypatch.delenv(var, raising=False)
    from vocab_agent.config import load_config

    cfg = load_config(str(env))
    assert cfg.review_enabled and cfg.review_interval_minutes == 20
