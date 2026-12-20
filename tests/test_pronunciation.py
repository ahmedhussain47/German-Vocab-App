"""Pronunciation voice notes: sent after each word, never able to break delivery."""

import importlib.util
from pathlib import Path

import pytest

from tests.conftest import FakeTelegram, make_agent, make_item
from vocab_agent.models import VocabularyItem
from vocab_agent.pronunciation import Pronouncer, spoken_text
from vocab_agent.telegram_sender import SendOutcome, SendResult

VOICE = Path(__file__).resolve().parents[1] / "voices" / "de_DE-thorsten-medium.onnx"


class FakePronouncer:
    def __init__(self, audio=b"OggS-fake", error=None):
        self.audio, self.error, self.calls = audio, error, []

    def ogg_for(self, item):
        self.calls.append(item.german)
        if self.error:
            raise self.error
        return self.audio


def fill(db, n=5):
    for i in range(n):
        db.add_item(VocabularyItem.model_validate(make_item(f"wort{i}")), "m:free")


def agent_with(config, db, pronouncer, telegram=None):
    agent, clock, _ = make_agent(config, db, telegram=telegram)
    agent.pronouncer = pronouncer
    return agent, clock


def test_voice_follows_word_as_reply(config, db):
    fill(db)
    agent, _ = agent_with(config, db, FakePronouncer())
    result, _record = agent.deliver_next()
    assert result.outcome == SendOutcome.OK
    assert agent.telegram.voices == [(b"OggS-fake", result.message_id)]


def test_review_also_gets_voice(config, db):
    cfg = config.model_copy(update={"daily_end_time": "17:40", "review_end_time": "00:00"})
    fill(db)
    agent, clock = agent_with(cfg, db, FakePronouncer())
    from datetime import datetime

    from tests.conftest import BERLIN

    clock.set(datetime(2026, 3, 10, 9, 7, tzinfo=BERLIN))
    agent.tick()
    clock.set(datetime(2026, 3, 10, 18, 7, tzinfo=BERLIN))
    r = agent.tick()
    assert r.reason.startswith("review")
    assert len(agent.telegram.voices) == 2


def test_no_pronouncer_sends_text_only(config, db):
    fill(db)
    agent, _ = agent_with(config, db, None)
    agent.deliver_next()
    assert agent.telegram.voices == []


def test_audio_error_never_blocks_the_word(config, db):
    fill(db)
    agent, _ = agent_with(config, db, FakePronouncer(error=RuntimeError("model broken")))
    result, record = agent.deliver_next()
    assert result.outcome == SendOutcome.OK
    assert db.get(record.vocabulary_id).delivery_status == "delivered"


def test_voice_send_failure_keeps_word_delivered(config, db):
    fill(db)
    tg = FakeTelegram()
    tg.voice_outcomes = [SendResult(SendOutcome.UNCERTAIN, error="timed out")]
    agent, _ = agent_with(config, db, FakePronouncer(), telegram=tg)
    result, record = agent.deliver_next()
    assert result.outcome == SendOutcome.OK
    assert db.get(record.vocabulary_id).delivery_status == "delivered"


def test_missing_model_file_means_no_audio(tmp_path):
    p = Pronouncer(tmp_path / "missing.onnx")
    assert not p.available()
    assert p.ogg_for(VocabularyItem.model_validate(make_item("dennoch"))) is None


def test_spoken_text_reads_article_and_example():
    noun = VocabularyItem.model_validate(
        make_item(
            "Sachverhalt", category="noun", article="der", example="Der Sachverhalt ist klar."
        )
    )
    assert spoken_text(noun) == "der Sachverhalt.\nDer Sachverhalt ist klar."
    two = VocabularyItem.model_validate(
        make_item("der Kommilitone / die Kommilitonin", category="noun", article="der")
    )
    assert spoken_text(two).startswith("der Kommilitone.\n")


def test_config_voice_creates_pronouncer(config, db):
    cfg = config.model_copy(update={"pronunciation_voice": "voices/x.onnx"})
    agent, _clock, _ = make_agent(cfg, db)
    assert isinstance(agent.pronouncer, Pronouncer)


@pytest.mark.skipif(
    not VOICE.is_file() or importlib.util.find_spec("piper_tts") is None,
    reason="voice model or tts extra not installed",
)
def test_real_voice_produces_ogg_opus():
    ogg = Pronouncer(VOICE).ogg_for(VocabularyItem.model_validate(make_item("dennoch")))
    assert ogg is not None and ogg[:4] == b"OggS" and len(ogg) > 2000
