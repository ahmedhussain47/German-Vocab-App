import sqlite3
from datetime import UTC, date, datetime

from tests.conftest import BERLIN, make_item
from vocab_agent.database import SCHEMA_VERSION, Database, local_day_bounds_utc
from vocab_agent.models import DeliveryStatus, VocabularyItem


def item(word, **kw):
    return VocabularyItem.model_validate(make_item(word, **kw))


def test_add_and_persist_across_instances(config):
    db = Database(config.database_path)
    assert db.add_item(item("dennoch"), "m:free")
    db2 = Database(config.database_path)  # simulates restart
    rec = db2.next_pending()
    assert rec.german == "dennoch"
    assert rec.llm_model == "m:free"
    assert rec.delivery_status == DeliveryStatus.PENDING
    assert rec.generation_timestamp is not None


def test_duplicate_lemma_rejected_across_statuses(db):
    assert db.add_item(item("Entscheidung", category="noun", article="die"), "m")
    # Same lemma written differently: with article, different casing.
    assert not db.add_item(item("die entscheidung", category="noun", article="die"), "m")
    rec = db.next_pending()
    db.claim(rec.vocabulary_id)
    db.mark_delivered(rec.vocabulary_id, 1, datetime.now(UTC))
    # Still a duplicate after delivery (no repeats across days).
    assert not db.add_item(
        item("Entscheidung", category="noun", article="die", lemma="entscheidung"), "m"
    )


def test_explicit_lemma_dedupes_inflected_forms(db):
    assert db.add_item(item("beziehen", lemma="sich beziehen auf"), "m")
    assert not db.add_item(item("bezieht sich auf", lemma="sich beziehen auf"), "m")


def test_claim_is_exclusive_and_recovery(db):
    db.add_item(item("dennoch"), "m")
    rec = db.next_pending()
    assert db.claim(rec.vocabulary_id)
    assert not db.claim(rec.vocabulary_id)
    assert db.recover_interrupted_sends() == 1
    assert db.get(rec.vocabulary_id).delivery_status == DeliveryStatus.UNCERTAIN


def test_delivered_count_uses_local_day(db):
    db.add_item(item("a1x"), "m")
    db.add_item(item("b2y"), "m")
    (r1,) = [db.next_pending()]
    db.claim(r1.vocabulary_id)
    # 23:30 UTC on Mar 9 is 00:30 Berlin on Mar 10.
    db.mark_delivered(r1.vocabulary_id, 1, datetime(2026, 3, 9, 23, 30, tzinfo=UTC))
    assert db.delivered_count_on(date(2026, 3, 10), BERLIN) == 1
    assert db.delivered_count_on(date(2026, 3, 9), BERLIN) == 0


def test_day_bounds_dst():
    # Spring forward (Mar 29 2026): 23-hour day. Fall back (Oct 25 2026): 25-hour day.
    s, e = local_day_bounds_utc(date(2026, 3, 29), BERLIN)
    assert (e - s).total_seconds() == 23 * 3600
    s, e = local_day_bounds_utc(date(2026, 10, 25), BERLIN)
    assert (e - s).total_seconds() == 25 * 3600


def test_export_csv(db, tmp_path):
    db.add_item(item("dennoch"), "m")
    out = tmp_path / "out.csv"
    assert db.export_csv(out) == 1
    text = out.read_text(encoding="utf-8-sig")
    assert "dennoch" in text and "llm_model" in text


def test_migration_from_legacy_schema_keeps_data(tmp_path):
    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(path)
    conn.execute(
        """CREATE TABLE vocabulary (
            id INTEGER PRIMARY KEY AUTOINCREMENT, vocabulary_id TEXT NOT NULL UNIQUE,
            german TEXT NOT NULL, lemma TEXT NOT NULL, meaning TEXT NOT NULL,
            category TEXT NOT NULL, cefr_level TEXT NOT NULL DEFAULT 'B2',
            german_example TEXT NOT NULL, english_translation TEXT NOT NULL,
            grammatical_info TEXT, delivery_status TEXT NOT NULL DEFAULT 'pending')"""
    )
    conn.execute(
        "INSERT INTO vocabulary (vocabulary_id, german, lemma, meaning, category, german_example,"
        " english_translation) VALUES ('old1','zumal','zumal','especially as','connector',"
        "'Ich bleibe, zumal es regnet.','I am staying, especially as it is raining.')"
    )
    conn.commit()
    conn.close()

    db = Database(path)
    assert db.schema_version() == SCHEMA_VERSION
    cols = {r[1] for r in sqlite3.connect(path).execute("PRAGMA table_info(vocabulary)")}
    assert {"llm_model", "telegram_message_id", "actual_delivery_timestamp"} <= cols
    rec = db.next_pending()
    assert rec.vocabulary_id == "old1" and rec.german == "zumal"
    assert db.is_duplicate("zumal")
    Database(path)  # migration is idempotent
