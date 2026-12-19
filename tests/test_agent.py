from datetime import timedelta

from tests.conftest import BERLIN, FakeTelegram, batch_json, make_agent, make_item, status_error
from vocab_agent.models import DeliveryStatus, VocabularyItem
from vocab_agent.telegram_sender import SendOutcome, SendResult


def fill(db, n, prefix="wort"):
    for i in range(n):
        db.add_item(VocabularyItem.model_validate(make_item(f"{prefix}{i}")), "m:free")


def test_refill_until_threshold_in_batches(config, db):
    words = [[f"w{b}x{i}" for i in range(5)] for b in range(3)]
    agent, _, fake = make_agent(config, db, [batch_json(*w) for w in words])
    added = agent.refill_queue(max_requests=3)
    assert added == 15
    assert len(fake.calls) == 3


def test_refill_skips_known_lemmas_and_sends_avoid_list(config, db):
    fill(db, 1, prefix="dennoch")  # lemma "dennoch0"
    agent, _, fake = make_agent(config, db, [batch_json("dennoch0", "zumal")])
    assert agent.refill_queue(max_requests=1) == 1
    assert "dennoch0" in fake.calls[0]["messages"][1]["content"]


def test_llm_outage_falls_back_to_queue(config, db):
    fill(db, 3)
    agent, _, _ = make_agent(config, db, [status_error(503)] * 10)
    assert agent.refill_queue(max_requests=1) == 0
    result, rec = agent.deliver_next()
    assert result.outcome == SendOutcome.OK and rec.german == "wort0"


def test_delivery_recorded_only_after_confirmation(config, db):
    fill(db, 1)
    agent, _, _ = make_agent(config, db)
    result, rec = agent.deliver_next()
    stored = db.get(rec.vocabulary_id)
    assert stored.delivery_status == DeliveryStatus.DELIVERED
    assert stored.telegram_message_id == result.message_id
    assert stored.actual_delivery_timestamp is not None
    assert agent.delivered_today() == 1


def test_daily_limit_enforced(config, db):
    cfg = config.model_copy(update={"daily_word_limit": 2})
    fill(db, 5)
    agent, _, _ = make_agent(cfg, db)
    assert agent.deliver_next()[0].outcome == SendOutcome.OK
    assert agent.deliver_next()[0].outcome == SendOutcome.OK
    result, rec = agent.deliver_next()
    assert result.outcome == SendOutcome.RETRY and rec is None
    assert len(agent.telegram.sent) == 2


def test_daily_reset_next_day(config, db):
    cfg = config.model_copy(update={"daily_word_limit": 1})
    fill(db, 3)
    agent, clock, _ = make_agent(cfg, db)
    clock.set(clock.dt.replace(hour=9))
    agent.deliver_next()
    assert agent.next_slot().date() == (clock.dt + timedelta(days=1)).date()


def test_retryable_failure_keeps_item_pending(config, db):
    fill(db, 1)
    tg = FakeTelegram(
        [SendResult(SendOutcome.RETRY, error="NetworkError: connection not established")]
    )
    agent, _, _ = make_agent(config, db, telegram=tg)
    _, rec = agent.deliver_next()
    assert db.get(rec.vocabulary_id).delivery_status == DeliveryStatus.PENDING
    _, rec2 = agent.deliver_next()
    assert rec2.vocabulary_id == rec.vocabulary_id  # same item retried
    assert db.get(rec.vocabulary_id).delivery_status == DeliveryStatus.DELIVERED


def test_uncertain_failure_never_resent_and_not_counted(config, db):
    fill(db, 2)
    tg = FakeTelegram([SendResult(SendOutcome.UNCERTAIN, error="TimedOut")])
    agent, _, _ = make_agent(config, db, telegram=tg)
    _, rec = agent.deliver_next()
    assert db.get(rec.vocabulary_id).delivery_status == DeliveryStatus.UNCERTAIN
    assert agent.delivered_today() == 0
    _, rec2 = agent.deliver_next()
    assert rec2.vocabulary_id != rec.vocabulary_id


def test_uncertain_send_still_spaces_next_slot(config, db):
    fill(db, 2)
    tg = FakeTelegram([SendResult(SendOutcome.UNCERTAIN, error="TimedOut")])
    agent, clock, _ = make_agent(config, db, telegram=tg)
    clock.set(clock.dt.replace(hour=10, minute=0))
    agent.deliver_next()
    nxt = agent.next_slot(allow_immediate=True)
    assert nxt - clock.dt.astimezone(BERLIN) >= timedelta(minutes=29)


def test_config_error_does_not_consume_items(config, db):
    fill(db, 1)
    tg = FakeTelegram([SendResult(SendOutcome.CONFIG, error="Forbidden")])
    agent, _, _ = make_agent(config, db, telegram=tg)
    _, rec = agent.deliver_next()
    assert db.get(rec.vocabulary_id).delivery_status == DeliveryStatus.PENDING


def test_rejected_content_marked_failed(config, db):
    fill(db, 2)
    tg = FakeTelegram([SendResult(SendOutcome.FAILED, error="BadRequest: can't parse entities")])
    agent, _, _ = make_agent(config, db, telegram=tg)
    _, rec = agent.deliver_next()
    assert db.get(rec.vocabulary_id).delivery_status == DeliveryStatus.FAILED


def test_delivery_job_due_sends_and_reschedules(config, db):
    fill(db, 50)
    agent, clock, _ = make_agent(config, db)
    clock.set(clock.dt.replace(hour=11, minute=0))
    nxt = agent.delivery_job(allow_immediate=True)
    assert len(agent.telegram.sent) == 1
    assert nxt == clock.dt.astimezone(BERLIN) + timedelta(minutes=30)
    assert db.get_state("next_delivery_at") == nxt.isoformat()


def test_delivery_job_not_due_does_not_send(config, db):
    fill(db, 50)
    agent, clock, _ = make_agent(config, db)
    clock.set(clock.dt.replace(hour=11, minute=0))
    agent.delivery_job(allow_immediate=True)
    clock.set(clock.dt + timedelta(minutes=10))
    agent.delivery_job()  # e.g. spurious early run
    assert len(agent.telegram.sent) == 1


def test_delivery_job_failure_schedules_retry_in_5_min(config, db):
    fill(db, 50)
    tg = FakeTelegram([SendResult(SendOutcome.RETRY, error="network down")])
    agent, clock, _ = make_agent(config, db, telegram=tg)
    clock.set(clock.dt.replace(hour=11, minute=0))
    nxt = agent.delivery_job(allow_immediate=True)
    assert nxt == clock.dt.astimezone(BERLIN) + timedelta(minutes=5)


def test_restart_recovery_respects_history(config, db):
    """A new agent instance on the same DB continues the day's count and spacing."""
    fill(db, 10)
    agent, clock, _ = make_agent(config, db)
    clock.set(clock.dt.replace(hour=9, minute=0))
    agent.deliver_next()
    agent.deliver_next()
    restarted, clock2, _ = make_agent(config, db)
    clock2.set(clock.dt + timedelta(minutes=5))
    assert restarted.delivered_today() == 2
    assert restarted.next_slot(allow_immediate=True) >= clock.dt.astimezone(BERLIN) + timedelta(
        minutes=29
    )


def test_crash_during_send_is_marked_uncertain(config, db):
    fill(db, 1)
    rec = db.next_pending()
    db.claim(rec.vocabulary_id)  # process "dies" here
    assert db.recover_interrupted_sends() == 1
    assert db.get(rec.vocabulary_id).delivery_status == DeliveryStatus.UNCERTAIN
