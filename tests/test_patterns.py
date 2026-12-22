"""English -> German pattern packs: validation, hourly schedule, safety."""

import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from tests.conftest import BERLIN, FakeTelegram, make_agent, make_item
from vocab_agent.database import Database
from vocab_agent.models import VocabularyItem
from vocab_agent.patterns import (
    BY_KEY,
    CATEGORIES,
    PACK_HEADER,
    PATTERN_JSON_SCHEMA,
    Category,
    PatternWord,
    build_pattern_messages,
    check_pattern,
    format_pack,
    parse_bank,
    parse_pattern_items,
)
from vocab_agent.telegram_sender import SendOutcome, SendResult

ITY = [
    ("quality", "Qualität"),
    ("identity", "Identität"),
    ("reality", "Realität"),
    ("activity", "Aktivität"),
    ("capacity", "Kapazität"),
    ("priority", "Priorität"),
    ("security", "Sicherheit"),  # wrong pattern on purpose: must be rejected
    ("university", "Universität"),
    ("mobility", "Mobilität"),
    ("stability", "Stabilität"),
    ("creativity", "Kreativität"),
    ("flexibility", "Flexibilität"),
]


def ity_batch(pairs=ITY):
    return json.dumps(
        {
            "items": [
                {
                    "english": en,
                    "german": de,
                    "article": "die",
                    "meaning": en,
                    "example": f"Die {de} ist wichtig.",
                    "translation": "This is the English translation.",
                    "kind": "cognate",
                }
                for en, de in pairs
            ]
        }
    )


Y_IE = [
    ("energy", "Energie"),
    ("strategy", "Strategie"),
    ("industry", "Industrie"),
    ("theory", "Theorie"),
    ("category", "Kategorie"),
    ("biography", "Biografie"),
    ("photography", "Fotografie"),
    ("philosophy", "Philosophie"),
    ("therapy", "Therapie"),
    ("melody", "Melodie"),
]


def y_batch():
    return json.dumps(
        {
            "items": [
                {
                    "english": en,
                    "german": de,
                    "article": "die",
                    "meaning": en,
                    "example": f"Die {de} ist interessant.",
                    "translation": "This is the English translation.",
                    "kind": "cognate",
                }
                for en, de in Y_IE
            ]
        }
    )


def tion_batch(n=10):
    """Made-up words that fit the -tion rule (only for filling packs in tests)."""
    return json.dumps(
        {
            "items": [
                {
                    "english": f"z{i}nation",
                    "german": f"Z{i}nation",
                    "article": "die",
                    "meaning": "m",
                    "example": "Das ist ein Beispiel.",
                    "translation": "This is the English translation.",
                    "kind": "cognate",
                }
                for i in range(n)
            ]
        }
    )


def generic_batch(prefix, n=10):
    """Words that pass any pattern without a spelling rule (e.g. 'tech')."""
    return json.dumps(
        {
            "items": [
                {
                    "english": f"{prefix}{i}",
                    "german": f"{prefix.capitalize()}wort{i}",
                    "article": "das",
                    "meaning": "m",
                    "example": "Das ist ein Beispiel.",
                    "translation": "This is the English translation.",
                    "kind": "cognate",
                }
                for i in range(n)
            ]
        }
    )


def at(agent, clock, h, m, day=10, before_send=None):
    clock.set(datetime(2026, 3, day, h, m, tzinfo=BERLIN))
    return agent.pattern_tick(before_send=before_send)


# ---- catalogue and validation -----------------------------------------------------
def test_catalogue_is_consistent():
    keys = [c.key for c in CATEGORIES]
    assert len(keys) == len(set(keys))
    for c in CATEGORIES:
        for rx in (c.en_re, c.de_re):
            if rx:
                re.compile(rx)
    assert sum(c.rounds for c in CATEGORIES) * 10 >= 3000  # room for about 3,000 words


def test_suffix_rule_rejects_loose_translation():
    result = parse_pattern_items(BY_KEY["ity"], json.loads(ity_batch()))
    assert "Sicherheit" in [label for label, _ in result.rejected]
    assert len(result.items) == 11


def test_article_split_and_headword():
    w = PatternWord.model_validate(
        {
            "english": "quality",
            "german": "die Qualität",
            "article": None,
            "meaning": "quality",
            "example": "Gute Qualität.",
            "translation": "This is the English translation.",
            "kind": "cognate",
        }
    )
    assert (w.article, w.german, w.headword) == ("die", "Qualität", "die Qualität")


@pytest.mark.parametrize(
    ("key", "english", "german", "ok"),
    [
        ("same", "hotel", "Hotel", True),
        ("same", "hotel", "Hostel", False),
        ("prefix_ver", "to sell", "verkaufen", True),
        ("prefix_ver", "to buy", "kaufen", False),
        ("ic_isch", "fantastic", "fantastisch", True),
        ("ic_isch", "fantastic", "toll", False),
        ("false_friends", "gift", "Gift", True),
    ],
)
def test_pattern_checks(key, english, german, ok):
    w = PatternWord.model_validate(
        {
            "english": english,
            "german": german,
            "article": None,
            "meaning": "x",
            "example": "Ein Satz.",
            "translation": "This is the English translation.",
            "kind": "cognate",
        }
    )
    assert (check_pattern(BY_KEY[key], w) is None) is ok


def test_prompt_states_accuracy_rules_and_avoid_list():
    msgs = build_pattern_messages(BY_KEY["ity"], 10, ["Qualität"], json_only_hint=True)
    text = msgs[0]["content"] + msgs[1]["content"]
    assert "Never invent" in text and "-ity → -ität" in text and "Qualität" in text


def test_pack_message_is_short_and_escaped():
    words = [
        {
            "german": "Gift",
            "article": "das",
            "meaning": "poison <b>",
            "english": "gift",
            "example": "Das ist Gift.",
            "translation": "This is the English translation.",
            "kind": "false_friend",
        }
    ]
    text = format_pack(BY_KEY["false_friends"], words, 0)
    assert text.startswith(PACK_HEADER)
    assert "<b>gift ≠ das Gift = poison &lt;b&gt;</b>" in text
    assert "\n    <i>Das ist Gift.</i>\n    This is the English translation." in text


# ---- hourly schedule ---------------------------------------------------------------
def test_first_pack_generated_and_sent_at_first_round(config, db):
    agent, clock, _fake = make_agent(config, db, llm_responses=[ity_batch(), generic_batch("y")])
    r = at(agent, clock, 8, 7)
    assert r.action == "sent" and "10 words" in r.reason
    msg = agent.telegram.sent[0]
    assert "-ity → -ität" in msg and "Sicherheit" not in msg
    assert "<b>quality → die Qualität</b>" in msg
    assert msg.count("\n    <i>") == 10  # one sentence per word
    assert msg.count("This is the English translation.") == 10  # and its translation


def test_ten_packs_per_day_hourly_inside_window(config, db, monkeypatch):
    import vocab_agent.agent as agent_mod
    from vocab_agent.patterns import Category

    monkeypatch.setattr(agent_mod, "CATEGORIES", (Category("free", "Free", "", rounds=50),))
    monkeypatch.setitem(agent_mod.BY_KEY, "free", agent_mod.CATEGORIES[0])
    cfg = config.model_copy(update={"daily_end_time": "17:40"})
    responses = [generic_batch(f"w{i}x") for i in range(40)]
    agent, clock, _ = make_agent(cfg, db, llm_responses=responses)
    sent = []
    t = datetime(2026, 3, 10, 6, 7, tzinfo=BERLIN)
    while t.day == 10:
        clock.set(t)
        if agent.pattern_tick().action == "sent":
            sent.append(t.strftime("%H:%M"))
        t += timedelta(minutes=15)
    assert sent == [f"{h:02d}:07" for h in range(8, 24)]  # 16 packs, 08:07 ... 23:07


def test_outside_window_does_nothing(config, db):
    agent, clock, fake = make_agent(config, db)
    for h, m in [(7, 52), (0, 7), (3, 7)]:
        r = at(agent, clock, h, m)
        assert r.action == "skipped" and "outside window" in r.reason
    assert fake.calls == []


def test_prefills_next_pack_between_hours(config, db):
    agent, clock, fake = make_agent(config, db, llm_responses=[ity_batch(), y_batch()])
    at(agent, clock, 8, 7)
    assert db.pending_pattern_batches() == 0 or len(fake.calls) == 1
    r = at(agent, clock, 8, 22)
    assert r.action == "skipped" and "next pattern pack" in r.reason
    assert db.pending_pattern_batches() == 1  # ready for 09:07


def test_failed_checkpoint_sends_nothing(config, db):
    agent, clock, _ = make_agent(config, db, llm_responses=[ity_batch()])
    r = at(agent, clock, 8, 7, before_send=lambda: False)
    assert r.action == "error" and agent.telegram.sent == []
    assert db.pending_pattern_batches() == 1  # still queued


def test_telegram_retry_keeps_pack_queued(config, db):
    tg = FakeTelegram([SendResult(SendOutcome.RETRY, error="down")])
    agent, clock, _ = make_agent(config, db, llm_responses=[ity_batch()], telegram=tg)
    assert at(agent, clock, 8, 7).action == "error"
    assert db.pending_pattern_batches() == 1
    assert at(agent, clock, 8, 22).action == "sent"


def test_uncertain_pack_is_never_resent(config, db):
    tg = FakeTelegram([SendResult(SendOutcome.UNCERTAIN, error="timeout")])
    agent, clock, _ = make_agent(
        config, db, llm_responses=[ity_batch(), generic_batch("y")], telegram=tg
    )
    at(agent, clock, 8, 7)
    assert db.pending_pattern_batches() == 0 or db.next_pattern_pack(10)[0] != "ity"
    assert at(agent, clock, 8, 22).action == "skipped"  # counts as sent for the hourly rhythm


def test_interrupted_send_becomes_uncertain(config, db):
    agent, _clock, _ = make_agent(config, db, llm_responses=[ity_batch()])
    agent.generate_pattern_batch()
    _key, words = db.next_pattern_pack(10)
    db.set_pattern_status([w["id"] for w in words], "sending")
    assert db.recover_pattern_sends() == 10
    assert db.pending_pattern_batches() == 0


def test_llm_down_skips_cleanly(config, db):
    from tests.conftest import status_error

    agent, clock, _ = make_agent(config, db, llm_responses=[status_error(500)] * 4)
    r = at(agent, clock, 8, 7)
    assert (r.action, r.exit_code) == ("skipped", 0)
    assert "waits for 10 words" in r.reason


def test_no_duplicates_across_batches_or_with_vocabulary(config, db):
    db.add_item(VocabularyItem.model_validate(make_item("Qualität")), "m:free")
    agent, _clock, _ = make_agent(config, db, llm_responses=[ity_batch(), ity_batch()])
    first = agent.generate_pattern_batch()
    assert first == 10  # 12 minus wrong pattern minus Qualität (already a vocabulary word)


def test_used_up_pattern_is_skipped_afterwards(config, db):
    agent, _clock, _fake = make_agent(config, db, llm_responses=[ity_batch(), ity_batch()])
    agent.generate_pattern_batch()  # ity round 1
    progress = agent._pattern_progress()
    progress["cursor"] = 0
    db.set_state("pattern_progress", json.dumps(progress))
    assert agent.generate_pattern_batch() < 4  # mostly repeats: pattern is used up
    assert "ity" in agent._pattern_progress()["done"]


def test_round_robin_moves_to_next_pattern(config, db):
    agent, _clock, fake = make_agent(config, db, llm_responses=[ity_batch(), generic_batch("y")])
    agent.generate_pattern_batch()
    agent.generate_pattern_batch()
    assert "-ity" in fake.calls[0]["messages"][1]["content"]
    assert "-y → -ie" in fake.calls[1]["messages"][1]["content"]


def test_widget_feed_includes_latest_pattern_words(config, db):
    agent, clock, _ = make_agent(config, db, llm_responses=[ity_batch(), generic_batch("y")])
    at(agent, clock, 8, 7)
    feed = agent.widget_feed()
    assert feed["patterns"][0]["pattern"] == "-ity → -ität"
    assert len(feed["patterns"]) == 10
    assert feed["patterns"][0]["translation"] == "This is the English translation."


def test_translation_must_differ_from_example():
    with pytest.raises(ValueError):
        PatternWord.model_validate(
            {
                "english": "quality",
                "german": "Qualität",
                "article": "die",
                "meaning": "quality",
                "example": "Gute Qualität.",
                "translation": "Gute Qualität.",
                "kind": "cognate",
            }
        )


def test_disabled_with_size_zero(config, db):
    cfg = config.model_copy(update={"pattern_pack_size": 0})
    agent, clock, fake = make_agent(cfg, db)
    assert at(agent, clock, 9, 7).reason == "pattern packs are off"
    assert fake.calls == []


def test_pattern_end_time_can_be_earlier(config, db):
    cfg = config.model_copy(update={"pattern_end_time": "17:40"})
    agent, clock, _ = make_agent(cfg, db)
    assert "outside window" in at(agent, clock, 18, 7).reason


def test_old_untranslated_pending_pack_is_dropped_on_upgrade(config, db):
    agent, clock, _ = make_agent(config, db, llm_responses=[ity_batch(), y_batch()])
    at(agent, clock, 8, 7)  # sends one pack
    at(agent, clock, 8, 22)  # prefills the next
    assert db.pending_pattern_batches() == 1
    with db.connect() as conn:  # simulate a database from before translations existed
        conn.execute("ALTER TABLE pattern_words DROP COLUMN translation")
    upgraded = Database(db.db_path)
    assert upgraded.pending_pattern_batches() == 0
    assert upgraded.pattern_sent_count() == 10  # sent history is kept


def test_widget_feed_lists_sent_batches(config, db):
    agent, clock, _ = make_agent(config, db, llm_responses=[ity_batch(), y_batch()])
    at(agent, clock, 8, 7)  # sends one pack
    at(agent, clock, 8, 22)  # prefills the next one, which is not sent yet
    batches = agent.widget_feed()["batches"]
    assert len(batches) == 1
    assert batches[0]["pattern"] == "-ity → -ität"
    assert len(batches[0]["words"]) == 10
    assert batches[0]["words"][0] == ["quality", "die Qualität"]


# ---- everyday words only -------------------------------------------------------
def _word(german, english, everyday="", article="die"):
    return {
        "english": english,
        "german": german,
        "article": article,
        "meaning": english,
        "example": f"Das ist {german}.",
        "translation": f"That is {english}.",
        "everyday": everyday,
        "kind": "cognate",
    }


def test_rare_words_are_rejected_by_frequency():
    data = {
        "items": [
            _word("Qualität", "quality"),
            _word("Universität", "university"),
            _word("Evidenz", "evidence"),
            _word("Zoologität", "zoology"),  # not a word at all
        ]
    }
    result = parse_pattern_items(BY_KEY["ity"], data, min_zipf=3.5)
    assert [w.german for w in result.items] == ["Qualität", "Universität"]
    assert {label for label, _ in result.rejected} == {"Evidenz", "Zoologität"}


def test_word_is_rejected_when_germans_say_something_else():
    data = {
        "items": [
            _word("Instanz", "instance", everyday="Beispiel"),
            _word("Distanz", "distance", everyday="die Entfernung, die Distanz"),
            _word("Toleranz", "tolerance", everyday="die Toleranz"),
        ]
    }
    result = parse_pattern_items(BY_KEY["ance"], data)
    assert [w.german for w in result.items] == ["Distanz", "Toleranz"]
    assert "Beispiel" in result.rejected[0][1]


def test_false_friends_skip_the_everyday_check():
    data = {
        "items": [
            {
                **_word("Gift", "gift", everyday="Geschenk", article="das"),
                "kind": "false_friend",
                "meaning": "poison",
            }
        ]
    }
    assert len(parse_pattern_items(BY_KEY["false_friends"], data).items) == 1


def test_prompt_asks_for_everyday_words():
    text = build_pattern_messages(BY_KEY["ity"], 10, [], json_only_hint=False)[0]["content"]
    assert "everyday life" in text and "Beweis" in text
    assert "everyday" in PATTERN_JSON_SCHEMA["schema"]["properties"]["items"]["items"]["required"]


def test_rare_words_in_an_old_queued_pack_are_dropped(config, db, monkeypatch):
    import vocab_agent.agent as agent_mod

    agent, clock, _ = make_agent(config, db, llm_responses=[ity_batch(), y_batch(), tion_batch()])
    at(agent, clock, 8, 7)
    at(agent, clock, 8, 22)  # queues the -y pack before the frequency rule
    config.pattern_min_zipf = 3.5
    import vocab_agent.patterns as patterns_mod

    fake_zipf = lambda w: 2.0 if w == "Strategie" else 5.0  # noqa: E731
    monkeypatch.setattr(agent_mod, "zipf", fake_zipf)
    monkeypatch.setattr(patterns_mod, "zipf", fake_zipf)
    r = at(agent, clock, 9, 7)
    assert r.action == "sent", r.reason
    msg = agent.telegram.sent[-1]
    assert "Energie" in msg and "Strategie" not in msg
    with db.connect() as conn:
        rows = conn.execute("SELECT german FROM pattern_words WHERE status = 'dropped'")
        assert [r[0] for r in rows] == ["Strategie"]


def test_short_pattern_is_filled_up_to_ten_from_the_next_pattern(config, db, monkeypatch):
    import vocab_agent.agent as agent_mod

    a = Category("aa", "Pattern A", "Rule A.", rounds=5)
    b = Category("bb", "Pattern B", "Rule B.", rounds=5)
    monkeypatch.setattr(agent_mod, "CATEGORIES", (a, b))
    monkeypatch.setitem(agent_mod.BY_KEY, "aa", a)
    monkeypatch.setitem(agent_mod.BY_KEY, "bb", b)
    agent, clock, fake = make_agent(
        config, db, llm_responses=[generic_batch("a", n=4), generic_batch("b", n=10)]
    )
    r = at(agent, clock, 8, 7)
    assert r.action == "sent" and "10 words" in r.reason, r.reason
    assert len(fake.calls) == 2
    msg = agent.telegram.sent[0]
    assert msg.index("<b>Pattern A</b>") < msg.index("<b>Pattern B</b>")
    assert msg.count("\n    <i>") == 10
    assert "10. <b>" in msg and "11. <b>" not in msg
    assert db.pending_pattern_batches() == 1  # the other 4 B words wait for the next pack
    batches = agent.widget_feed()["batches"]
    assert len(batches) == 1 and len(batches[0]["words"]) == 10
    assert batches[0]["pattern"] == "Pattern A + Pattern B"


def test_never_sends_fewer_than_ten(config, db):
    agent, clock, _ = make_agent(config, db, llm_responses=[ity_batch(ITY[:6])])
    r = at(agent, clock, 8, 7)
    assert r.action == "skipped" and "waits for 10 words" in r.reason
    assert agent.telegram.sent == []


# ---- researched word bank ------------------------------------------------------
BANK = """# comment
ity | quality | die Qualität | | Die Qualität ist gut. | The quality is good.
ity | security | die Sicherheit | | Sicherheit geht vor. | Safety comes first.
ity | identity | die Identität | | Zeig mir deine Identität. | Show me your identity.
nope | x | das X | | Ein Satz. | A sentence.
too | few | fields
"""


def test_parse_bank_checks_every_word():
    accepted, rejected = parse_bank(BANK)
    assert [(k, w.headword) for k, w in accepted] == [
        ("ity", "die Qualität"),
        ("ity", "die Identität"),
    ]
    assert len(rejected) == 3  # wrong pattern, unknown pattern, bad line


def test_word_bank_is_sent_without_any_llm_call(config, db):
    lines = [
        f"tech | thing{i} | das Ding{i} | | Das ist Ding{i}. | That is thing {i}."
        for i in range(25)
    ]
    Path(config.pattern_bank_file).write_text("\n".join(lines), encoding="utf-8")
    agent, clock, fake = make_agent(config, db, llm_responses=[])
    r = at(agent, clock, 8, 7)
    assert r.action == "sent" and "10 words" in r.reason, r.reason
    assert fake.calls == []  # straight from the bank
    assert "thing0 → das Ding0" in agent.telegram.sent[0]
    assert len(db.pending_pattern_words()) == 15
    assert agent.sync_pattern_bank() == 0  # unchanged file: nothing re-imported


def test_real_word_bank_parses_cleanly():
    text = (Path(__file__).parent.parent / "data" / "pattern_bank.txt").read_text("utf-8")
    accepted, _rejected = parse_bank(text)
    assert len(accepted) > 500
    assert len({w.lemma for _k, w in accepted}) > 450
