"""The user's own word list: imported from JSON, sent first, 2 per tick, 40 per day."""

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from tests.conftest import BERLIN, FakeTelegram, make_agent, make_item
from vocab_agent.agent import REVIEW_HEADER, SPECIAL_HEADER
from vocab_agent.models import VocabularyItem
from vocab_agent.telegram_sender import SendOutcome, SendResult

REPO_FILE = Path(__file__).resolve().parents[1] / "data" / "special_words.json"


def write_words(path, words, priority=1):
    items = [dict(make_item(w), priority=priority) for w in words]
    Path(path).write_text(json.dumps({"items": items}), encoding="utf-8")


def fill_llm(db, n):
    for i in range(n):
        db.add_item(VocabularyItem.model_validate(make_item(f"ki{i}")), "m:free")


@pytest.fixture
def scfg(config):
    return config.model_copy(
        update={"daily_end_time": "17:40", "review_end_time": "00:00", "daily_word_limit": 20}
    )


def at(agent, clock, h, m, day=10):
    clock.set(datetime(2026, 3, day, h, m, tzinfo=BERLIN))
    return agent.tick()


def run_day(agent, clock, day=10, end=(23, 59)):
    t = datetime(2026, 3, day, 8, 7, tzinfo=BERLIN)
    stop = datetime(2026, 3, day, *end, tzinfo=BERLIN)
    out = []
    while t <= stop:
        clock.set(t)
        out.append((t, agent.tick()))
        t += timedelta(minutes=15)
    return out


def sent_words(agent):
    return [m for m in agent.telegram.sent if not m.startswith(REVIEW_HEADER)]


# ---- the shipped word file -------------------------------------------------------
def test_repo_word_file_is_valid_and_complete():
    raw = json.loads(REPO_FILE.read_text(encoding="utf-8"))
    items = raw["items"]
    lemmas = []
    for entry in items:
        item = VocabularyItem.model_validate({k: v for k, v in entry.items() if k != "priority"})
        lemmas.append(item.lemma)
    assert len(items) == 109
    assert len(set(lemmas)) == len(lemmas)  # no duplicates
    assert [e["priority"] for e in items[:10]] == [2] * 10
    assert all(e["priority"] == 1 for e in items[10:])
    assert items[0]["german"] == "vertraut" and items[9]["german"] == "beitragen zu"


# ---- import -------------------------------------------------------------------
def test_import_once_and_idempotent(scfg, db):
    write_words(scfg.special_words_file, ["eins", "zwei", "drei"])
    agent, _clock, _ = make_agent(scfg, db)
    assert agent.sync_special_words() == 3
    db.flush()
    before = hashlib.sha256(Path(scfg.database_path).read_bytes()).hexdigest()
    assert agent.sync_special_words() == 0  # unchanged file: no write at all
    db.flush()
    assert hashlib.sha256(Path(scfg.database_path).read_bytes()).hexdigest() == before
    assert db.special_progress() == (0, 3, 3)


def test_changed_file_imports_only_new_words(scfg, db):
    write_words(scfg.special_words_file, ["eins", "zwei"])
    agent, _clock, _ = make_agent(scfg, db)
    agent.sync_special_words()
    write_words(scfg.special_words_file, ["eins", "zwei", "neu"])
    assert agent.sync_special_words() == 1
    assert db.special_progress()[2] == 3


def test_already_queued_ai_word_is_moved_to_front(scfg, db):
    fill_llm(db, 3)  # ki0, ki1, ki2 queued by the LLM
    write_words(scfg.special_words_file, ["ki2"])
    agent, _clock, _ = make_agent(scfg, db)
    agent.sync_special_words()
    assert db.next_pending().german == "ki2"
    assert db.next_pending().priority == 1


def test_already_delivered_word_is_not_queued_again(scfg, db):
    fill_llm(db, 1)
    agent, clock, _ = make_agent(scfg, db)
    at(agent, clock, 9, 7)  # delivers ki0
    write_words(scfg.special_words_file, ["ki0"])
    assert agent.sync_special_words() == 0
    assert db.special_progress() == (0, 0, 0)


def test_broken_file_is_ignored_without_crashing(scfg, db):
    Path(scfg.special_words_file).write_text("{not json", encoding="utf-8")
    fill_llm(db, 5)
    agent, clock, _ = make_agent(scfg, db)
    assert at(agent, clock, 9, 7).action == "sent"


def test_invalid_entry_is_skipped_others_imported(scfg, db):
    items = [dict(make_item("gut"), priority=1), {"german": "kaputt", "priority": 1}]
    Path(scfg.special_words_file).write_text(json.dumps({"items": items}), encoding="utf-8")
    agent, _clock, _ = make_agent(scfg, db)
    assert agent.sync_special_words() == 1


# ---- order and pace ------------------------------------------------------------
def test_priority_2_then_priority_1_then_ai_words(scfg, db):
    fill_llm(db, 5)
    items = [dict(make_item("normal"), priority=1), dict(make_item("wichtig"), priority=2)]
    Path(scfg.special_words_file).write_text(json.dumps({"items": items}), encoding="utf-8")
    agent, clock, _ = make_agent(scfg, db)
    at(agent, clock, 8, 7)  # both special words in one tick
    at(agent, clock, 8, 37)  # then normal pace: AI word
    first = sent_words(agent)
    assert "wichtig" in first[0] and "normal" in first[1] and "ki0" in first[2]


def test_two_words_every_15_minutes_until_40_then_reviews(scfg, db):
    write_words(scfg.special_words_file, [f"wort{i}" for i in range(109)])
    fill_llm(db, 50)
    agent, clock, _ = make_agent(scfg, db)
    results = run_day(agent, clock)
    new = [(t, r) for t, r in results if r.action == "sent" and not r.reason.startswith("review")]
    assert all(r.reason.count("Telegram message") == 2 for _, r in new)
    assert len(new) == 20  # 20 ticks x 2 words = 40
    assert new[0][0].strftime("%H:%M") == "08:07"
    assert new[-1][0].strftime("%H:%M") == "12:52"
    assert agent.delivered_today() == 40
    reviews = [(t, r) for t, r in results if r.reason.startswith("review")]
    assert reviews[0][0].strftime("%H:%M") == "13:07"
    assert reviews[-1][0].strftime("%H:%M") == "23:52"
    assert all("ki" not in m for m in sent_words(agent))  # no AI words while list remains


def test_whole_list_takes_three_days_then_back_to_normal(scfg, db):
    write_words(scfg.special_words_file, [f"wort{i}" for i in range(109)])
    fill_llm(db, 60)
    agent, clock, _ = make_agent(scfg, db)
    counts = []
    for day in (10, 11, 12, 13):
        before = len(sent_words(agent))
        run_day(agent, clock, day=day)
        counts.append(len(sent_words(agent)) - before)
    assert counts[:2] == [40, 40]
    # Day 3: the last 29 of the list (2 per tick), then normal pace for AI words: the
    # list ends above the normal limit of 20, so no AI words that day.
    assert counts[2] == 29
    assert db.special_progress() == (109, 0, 109)
    assert counts[3] == 20  # day 4: back to normal, 20 AI words, 1 per tick
    day4 = sent_words(agent)[-20:]
    assert all("ki" in m for m in day4)


def test_normal_pace_after_list_is_one_word_per_30_minutes(scfg, db):
    write_words(scfg.special_words_file, ["a1", "a2"])
    fill_llm(db, 30)
    agent, clock, _ = make_agent(scfg, db)
    r = at(agent, clock, 8, 7)
    assert r.reason.count("Telegram message") == 2  # the two special words
    assert at(agent, clock, 8, 22).action == "skipped"  # 15 min: normal 25-min gap again
    r = at(agent, clock, 8, 37)
    assert r.action == "sent" and r.reason.count("Telegram message") == 1


def test_special_header_with_progress(scfg, db):
    write_words(scfg.special_words_file, ["eins", "zwei", "drei"])
    agent, clock, _ = make_agent(scfg, db)
    at(agent, clock, 8, 7)
    assert agent.telegram.sent[0].startswith(f"{SPECIAL_HEADER} · 1/3")
    assert agent.telegram.sent[1].startswith(f"{SPECIAL_HEADER} · 2/3")


def test_second_word_failure_keeps_first(scfg, db):
    write_words(scfg.special_words_file, ["eins", "zwei", "drei"])
    tg = FakeTelegram([SendResult(SendOutcome.OK, message_id=1), SendResult(SendOutcome.RETRY)])
    agent, clock, _ = make_agent(scfg, db, telegram=tg)
    r = at(agent, clock, 8, 7)
    assert r.action == "sent" and r.reason.count("Telegram message") == 1
    assert db.special_progress() == (1, 2, 3)  # second word still queued, not lost
    r = at(agent, clock, 8, 22)
    assert r.reason.count("Telegram message") == 2


def test_each_word_gets_its_own_checkpoint(scfg, db):
    write_words(scfg.special_words_file, ["eins", "zwei"])
    agent, clock, _ = make_agent(scfg, db)
    calls = []
    clock.set(datetime(2026, 3, 10, 8, 7, tzinfo=BERLIN))
    agent.tick(before_send=lambda: calls.append(1) or True)
    assert len(calls) == 2


def test_off_grid_start_does_not_skip_the_next_round(scfg, db):
    write_words(scfg.special_words_file, [f"w{i}" for i in range(10)])
    agent, clock, _ = make_agent(scfg, db)
    assert at(agent, clock, 12, 12).reason.count("Telegram message") == 2  # run started late
    clock.set(datetime(2026, 3, 10, 12, 22, 5, tzinfo=BERLIN))  # next round, 9m53s later
    assert agent.tick().reason.count("Telegram message") == 2
