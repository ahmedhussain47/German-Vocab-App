"""SQLite persistence: vocabulary queue, delivery history and scheduler state."""

from __future__ import annotations

import csv
import logging
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from vocab_agent.models import DeliveryStatus, QueueStats, VocabularyItem, VocabularyRecord

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 5

# Column name -> SQL type/definition used when adding to an older table.
COLUMNS: dict[str, str] = {
    "vocabulary_id": "TEXT",
    "german": "TEXT NOT NULL DEFAULT ''",
    "lemma": "TEXT NOT NULL DEFAULT ''",
    "meaning": "TEXT NOT NULL DEFAULT ''",
    "category": "TEXT NOT NULL DEFAULT 'expression'",
    "cefr_level": "TEXT NOT NULL DEFAULT 'B2'",
    "german_example": "TEXT NOT NULL DEFAULT ''",
    "english_translation": "TEXT NOT NULL DEFAULT ''",
    "grammatical_info": "TEXT",
    "article": "TEXT",
    "plural": "TEXT",
    "prepositions": "TEXT",
    "cases": "TEXT",
    "generation_timestamp": "TIMESTAMP",
    "scheduled_delivery_timestamp": "TIMESTAMP",
    "actual_delivery_timestamp": "TIMESTAMP",
    "telegram_message_id": "INTEGER",
    "delivery_status": "TEXT NOT NULL DEFAULT 'pending'",
    "llm_model": "TEXT",
    "priority": "INTEGER NOT NULL DEFAULT 0",  # > 0: the user's own words, sent first
    "last_error": "TEXT",
    "created_at": "TIMESTAMP",
    "updated_at": "TIMESTAMP",
}


def utcnow() -> datetime:
    return datetime.now(UTC)


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def _parse(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(str(value))
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def local_day_bounds_utc(day: date, tz: ZoneInfo) -> tuple[datetime, datetime]:
    """UTC instants of local midnight at the start and end of `day` (DST-aware)."""
    start = datetime.combine(day, time(0, 0), tzinfo=tz)
    end = datetime.combine(day + timedelta(days=1), time(0, 0), tzinfo=tz)
    return start.astimezone(UTC), end.astimezone(UTC)


class Database:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ---- schema / migrations -------------------------------------------
    def _migrate(self) -> None:
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            cols_sql = ",\n".join(f"{name} {sql}" for name, sql in COLUMNS.items())
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS vocabulary ("
                f"id INTEGER PRIMARY KEY AUTOINCREMENT,\n{cols_sql})"
            )
            existing = {r["name"] for r in conn.execute("PRAGMA table_info(vocabulary)")}
            for name, sql in COLUMNS.items():
                if name not in existing:
                    logger.info("Migrating: adding column vocabulary.%s", name)
                    conn.execute(f"ALTER TABLE vocabulary ADD COLUMN {name} {sql}")
            # Backfill ids for rows created before vocabulary_id existed.
            for row in conn.execute(
                "SELECT id FROM vocabulary WHERE vocabulary_id IS NULL OR vocabulary_id = ''"
            ).fetchall():
                conn.execute(
                    "UPDATE vocabulary SET vocabulary_id = ? WHERE id = ?",
                    (uuid.uuid4().hex, row["id"]),
                )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_vocab_uid ON vocabulary(vocabulary_id)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_vocab_lemma ON vocabulary(lemma)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vocab_status ON vocabulary(delivery_status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vocab_delivered "
                "ON vocabulary(actual_delivery_timestamp)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS scheduler_state (key TEXT PRIMARY KEY, value TEXT)"
            )
            # Repetitions of already delivered words (one row per review message).
            conn.execute(
                "CREATE TABLE IF NOT EXISTS reviews ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, vocabulary_id TEXT NOT NULL, "
                "sent_ts TIMESTAMP NOT NULL, telegram_message_id INTEGER, "
                "status TEXT NOT NULL DEFAULT 'delivered')"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_reviews_ts ON reviews(sent_ts)")
            # English -> German pattern words, sent in hourly packs (one batch = one pack).
            conn.execute(
                "CREATE TABLE IF NOT EXISTS pattern_words ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id INTEGER NOT NULL, "
                "category TEXT NOT NULL, english TEXT NOT NULL, german TEXT NOT NULL, "
                "article TEXT, meaning TEXT NOT NULL, example TEXT NOT NULL, kind TEXT, "
                "lemma TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', "
                "sent_ts TIMESTAMP, telegram_message_id INTEGER, model TEXT, created_at TIMESTAMP)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_pattern_lemma ON pattern_words(lemma)")
            pattern_cols = {r["name"] for r in conn.execute("PRAGMA table_info(pattern_words)")}
            if "translation" not in pattern_cols:
                conn.execute("ALTER TABLE pattern_words ADD COLUMN translation TEXT")
                # Packs prepared before sentence translations existed are made again.
                conn.execute(
                    "DELETE FROM pattern_words WHERE status = 'pending' "
                    "AND (translation IS NULL OR translation = '')"
                )
            # Only write when needed: a no-op run must leave the file byte-identical, so the
            # GitHub workflow does not commit an unchanged database.
            if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def flush(self) -> None:
        """Merge the WAL into the main file so it can be committed as a single file."""
        with self.connect() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def schema_version(self) -> int:
        with self.connect() as conn:
            return conn.execute("PRAGMA user_version").fetchone()[0]

    # ---- key/value state ---------------------------------------------------
    def set_state(self, key: str, value: str | None) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO scheduler_state(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def get_state(self, key: str) -> str | None:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM scheduler_state WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else None

    # ---- vocabulary ------------------------------------------------------
    def known_lemmas(self) -> set[str]:
        with self.connect() as conn:
            return {r["lemma"] for r in conn.execute("SELECT lemma FROM vocabulary")}

    def recent_lemmas(self, limit: int = 400) -> list[str]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT lemma FROM vocabulary ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [r["lemma"] for r in rows]

    def is_duplicate(self, lemma: str) -> bool:
        with self.connect() as conn:
            return (
                conn.execute(
                    "SELECT 1 FROM vocabulary WHERE lemma = ? LIMIT 1", (lemma,)
                ).fetchone()
                is not None
            )

    def add_item(self, item: VocabularyItem, model: str, priority: int = 0) -> bool:
        """Queue an item. Returns False if its lemma already exists (any status, any day)."""
        if self.is_duplicate(item.lemma):
            return False
        now = _iso(utcnow())
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO vocabulary (vocabulary_id, german, lemma, meaning, category,
                   cefr_level, german_example, english_translation, grammatical_info, article,
                   plural, prepositions, cases, generation_timestamp, delivery_status, llm_model,
                   created_at, updated_at, priority)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    uuid.uuid4().hex,
                    item.german,
                    item.lemma,
                    item.meaning,
                    item.category.value,
                    item.cefr_level,
                    item.example,
                    item.translation,
                    item.grammar or None,
                    item.article,
                    item.plural,
                    item.prepositions,
                    item.cases,
                    now,
                    DeliveryStatus.PENDING.value,
                    model,
                    now,
                    now,
                    priority,
                ),
            )
        return True

    def import_special(self, items: list[tuple[VocabularyItem, int]]) -> tuple[int, int]:
        """Add the user's own words with a priority. Returns (added, raised).

        A word already queued (e.g. generated by the LLM) only gets its priority raised;
        a word already delivered is not queued again (the evening repeats cover it).
        """
        added = raised = 0
        for item, priority in items:
            if self.add_item(item, "user-list", priority=priority):
                added += 1
                continue
            with self.connect() as conn:
                cur = conn.execute(
                    "UPDATE vocabulary SET priority = ? WHERE lemma = ? "
                    "AND delivery_status = 'pending' AND priority < ?",
                    (priority, item.lemma, priority),
                )
                raised += cur.rowcount
        return added, raised

    def special_progress(self) -> tuple[int, int, int]:
        """(delivered, pending, total) over the user's own words."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT SUM(delivery_status = 'delivered'), SUM(delivery_status = 'pending'), "
                "COUNT(*) FROM vocabulary WHERE priority > 0"
            ).fetchone()
            return (row[0] or 0, row[1] or 0, row[2] or 0)

    def next_pending(self) -> VocabularyRecord | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM vocabulary WHERE delivery_status = 'pending' "
                "ORDER BY priority DESC, id LIMIT 1"
            ).fetchone()
            return self._row(row) if row else None

    def claim(self, vocabulary_id: str) -> bool:
        """Atomically move an item from pending to sending. False if someone else got it."""
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE vocabulary SET delivery_status = 'sending', updated_at = ? "
                "WHERE vocabulary_id = ? AND delivery_status = 'pending'",
                (_iso(utcnow()), vocabulary_id),
            )
            return cur.rowcount == 1

    def release_claim(self, vocabulary_id: str, error: str) -> None:
        """Return a claimed item to the queue (only when it was definitely not sent)."""
        self._update(
            vocabulary_id, delivery_status=DeliveryStatus.PENDING.value, last_error=error[:500]
        )

    def recover_interrupted_sends(self) -> int:
        """Items left in 'sending' by a crash may have been delivered: mark them uncertain."""
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE vocabulary SET delivery_status = 'uncertain', "
                "last_error = 'process stopped during send', updated_at = ? "
                "WHERE delivery_status = 'sending'",
                (_iso(utcnow()),),
            )
            return cur.rowcount

    def mark_scheduled(self, vocabulary_id: str, when: datetime) -> None:
        self._update(vocabulary_id, scheduled_delivery_timestamp=_iso(when))

    def mark_delivered(self, vocabulary_id: str, message_id: int, when: datetime) -> None:
        self._update(
            vocabulary_id,
            delivery_status=DeliveryStatus.DELIVERED.value,
            telegram_message_id=message_id,
            actual_delivery_timestamp=_iso(when),
            last_error=None,
        )

    def mark_status(self, vocabulary_id: str, status: DeliveryStatus, error: str) -> None:
        self._update(vocabulary_id, delivery_status=status.value, last_error=error[:500])

    def note_error(self, vocabulary_id: str, error: str) -> None:
        self._update(vocabulary_id, last_error=error[:500])

    def _update(self, vocabulary_id: str, **fields: object) -> None:
        fields["updated_at"] = _iso(utcnow())
        assignments = ", ".join(f"{k} = ?" for k in fields)
        with self.connect() as conn:
            conn.execute(
                f"UPDATE vocabulary SET {assignments} WHERE vocabulary_id = ?",
                (*fields.values(), vocabulary_id),
            )

    def get(self, vocabulary_id: str) -> VocabularyRecord | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM vocabulary WHERE vocabulary_id = ?", (vocabulary_id,)
            ).fetchone()
            return self._row(row) if row else None

    # ---- delivery accounting --------------------------------------------
    def delivered_count_on(self, day: date, tz: ZoneInfo) -> int:
        start, end = local_day_bounds_utc(day, tz)
        with self.connect() as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM vocabulary WHERE delivery_status = 'delivered' "
                "AND actual_delivery_timestamp >= ? AND actual_delivery_timestamp < ?",
                (_iso(start), _iso(end)),
            ).fetchone()[0]

    def last_delivery_time(self) -> datetime | None:
        with self.connect() as conn:
            # Uncertain sends count for spacing (they may have arrived), not for the daily limit.
            row = conn.execute(
                "SELECT MAX(t) AS t FROM ("
                " SELECT MAX(actual_delivery_timestamp) AS t FROM vocabulary"
                " WHERE delivery_status = 'delivered'"
                " UNION ALL"
                " SELECT MAX(scheduled_delivery_timestamp) FROM vocabulary"
                " WHERE delivery_status = 'uncertain')"
            ).fetchone()
            return _parse(row["t"]) if row else None

    # ---- English -> German pattern packs ---------------------------------------
    def known_pattern_lemmas(self, category: str | None = None) -> list[str]:
        with self.connect() as conn:
            if category:
                rows = conn.execute(
                    "SELECT german FROM pattern_words WHERE category = ? ORDER BY id", (category,)
                )
            else:
                rows = conn.execute("SELECT german FROM pattern_words ORDER BY id")
            return [r[0] for r in rows]

    def add_pattern_batch(self, category: str, words: list, model: str, limit: int = 10) -> int:
        """Store up to `limit` new words as one batch; skips words already known anywhere."""
        now = _iso(utcnow())
        added = 0
        with self.connect() as conn:
            batch_id = (
                conn.execute("SELECT MAX(batch_id) FROM pattern_words").fetchone()[0] or 0
            ) + 1
            for w in words:
                if added >= limit:
                    break
                known = conn.execute(
                    "SELECT 1 FROM pattern_words WHERE lemma = ? UNION ALL "
                    "SELECT 1 FROM vocabulary WHERE lemma = ? LIMIT 1",
                    (w.lemma, w.lemma),
                ).fetchone()
                if known:
                    continue
                conn.execute(
                    "INSERT INTO pattern_words (batch_id, category, english, german, article, "
                    "meaning, example, translation, kind, lemma, model, created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        batch_id,
                        category,
                        w.english,
                        w.german,
                        w.article,
                        w.meaning,
                        w.example,
                        w.translation,
                        w.kind,
                        w.lemma,
                        model,
                        now,
                    ),
                )
                added += 1
        return added

    def pending_pattern_batches(self) -> int:
        with self.connect() as conn:
            return conn.execute(
                "SELECT COUNT(DISTINCT batch_id) FROM pattern_words WHERE status = 'pending'"
            ).fetchone()[0]

    def pending_pattern_words(self) -> list[dict]:
        """All queued pattern words, oldest batch first, in pack order."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM pattern_words WHERE status = 'pending' ORDER BY batch_id, id"
            ).fetchall()
            return [dict(r) for r in rows]

    def next_pattern_pack(self, limit: int) -> tuple[str, list[dict]] | None:
        """(category, words) of the oldest pending batch."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT batch_id, category FROM pattern_words WHERE status = 'pending' "
                "ORDER BY batch_id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            words = conn.execute(
                "SELECT * FROM pattern_words WHERE batch_id = ? AND status = 'pending' "
                "ORDER BY id LIMIT ?",
                (row["batch_id"], limit),
            ).fetchall()
            return row["category"], [dict(w) for w in words]

    def set_pattern_status(
        self,
        ids: list[int],
        status: str,
        when: datetime | None = None,
        message_id: int | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.executemany(
                "UPDATE pattern_words SET status = ?, sent_ts = COALESCE(?, sent_ts), "
                "telegram_message_id = COALESCE(?, telegram_message_id) WHERE id = ?",
                [(status, _iso(when), message_id, i) for i in ids],
            )

    def release_pattern_claim(self, ids: list[int]) -> None:
        with self.connect() as conn:
            conn.executemany(
                "UPDATE pattern_words SET status = 'pending', sent_ts = NULL WHERE id = ?",
                [(i,) for i in ids],
            )

    def recover_pattern_sends(self) -> int:
        with self.connect() as conn:
            return conn.execute(
                "UPDATE pattern_words SET status = 'uncertain' WHERE status = 'sending'"
            ).rowcount

    def last_pattern_pack_time(self) -> datetime | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT MAX(sent_ts) FROM pattern_words WHERE status IN ('sent', 'uncertain')"
            ).fetchone()
            return _parse(row[0]) if row else None

    def pattern_sent_count(self) -> int:
        with self.connect() as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM pattern_words WHERE status IN ('sent', 'uncertain')"
            ).fetchone()[0]

    def recent_pattern_words(self, limit: int = 10) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM pattern_words WHERE status = 'sent' "
                "ORDER BY sent_ts DESC, id LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def sent_pattern_batches(self, limit: int = 400) -> list[tuple[int, str, list[dict]]]:
        """Sent packs (one Telegram message each), oldest first, as
        (first batch_id, category of the first word, words in pack order).

        A pack can hold words from more than one pattern. With more than `limit` packs, the
        newest `limit` are returned.
        """
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM pattern_words WHERE status = 'sent' ORDER BY sent_ts, batch_id, id"
            ).fetchall()
        packs: dict[object, tuple[int, str, list[dict]]] = {}
        for r in rows:
            key = r["telegram_message_id"] or f"b{r['batch_id']}"
            packs.setdefault(key, (r["batch_id"], r["category"], []))[2].append(dict(r))
        return list(packs.values())[-limit:] if limit > 0 else []

    # ---- reviews (repetition of delivered words) ------------------------------
    def pick_review_word(self, day: date, tz: ZoneInfo) -> VocabularyRecord | None:
        """The word to repeat next: today's words, least repeated today first, oldest first.

        On a day without new words, falls back to words from the last 7 days.
        """
        start, end = local_day_bounds_utc(day, tz)
        week_start, _ = local_day_bounds_utc(day - timedelta(days=6), tz)
        query = (
            "SELECT v.* FROM vocabulary v LEFT JOIN ("
            "  SELECT vocabulary_id, COUNT(*) AS n FROM reviews WHERE sent_ts >= ?"
            "  GROUP BY vocabulary_id) r ON r.vocabulary_id = v.vocabulary_id "
            "WHERE v.delivery_status = 'delivered' "
            "AND v.actual_delivery_timestamp >= ? AND v.actual_delivery_timestamp < ? "
            "ORDER BY COALESCE(r.n, 0), v.actual_delivery_timestamp, v.id LIMIT 1"
        )
        with self.connect() as conn:
            row = conn.execute(query, (_iso(start), _iso(start), _iso(end))).fetchone()
            if row is None:
                row = conn.execute(
                    query, (_iso(week_start), _iso(week_start), _iso(end))
                ).fetchone()
            return self._row(row) if row else None

    def add_review(
        self, vocabulary_id: str, when: datetime, message_id: int | None, status: str
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO reviews (vocabulary_id, sent_ts, telegram_message_id, status) "
                "VALUES (?, ?, ?, ?)",
                (vocabulary_id, _iso(when), message_id, status),
            )

    def last_review_time(self) -> datetime | None:
        with self.connect() as conn:
            row = conn.execute("SELECT MAX(sent_ts) AS t FROM reviews").fetchone()
            return _parse(row["t"]) if row else None

    def review_count_on(self, day: date, tz: ZoneInfo) -> int:
        start, end = local_day_bounds_utc(day, tz)
        with self.connect() as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM reviews WHERE status = 'delivered' "
                "AND sent_ts >= ? AND sent_ts < ?",
                (_iso(start), _iso(end)),
            ).fetchone()[0]

    def queue_stats(self, today: date, tz: ZoneInfo) -> QueueStats:
        with self.connect() as conn:
            counts = {
                r["delivery_status"]: r["n"]
                for r in conn.execute(
                    "SELECT delivery_status, COUNT(*) AS n FROM vocabulary GROUP BY delivery_status"
                )
            }
            by_cat = {
                r["category"]: r["n"]
                for r in conn.execute(
                    "SELECT category, COUNT(*) AS n FROM vocabulary "
                    "WHERE delivery_status = 'pending' GROUP BY category ORDER BY n DESC"
                )
            }
        return QueueStats(
            pending=counts.get("pending", 0),
            delivered_today=self.delivered_count_on(today, tz),
            delivered_total=counts.get("delivered", 0),
            failed=counts.get("failed", 0),
            uncertain=counts.get("uncertain", 0),
            by_category=by_cat,
        )

    def export_csv(self, output_path: str | Path) -> int:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM vocabulary ORDER BY id").fetchall()
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            if rows:
                writer.writerow(rows[0].keys())
            writer.writerows([tuple(r) for r in rows])
        return len(rows)

    @staticmethod
    def _row(row: sqlite3.Row) -> VocabularyRecord:
        d = dict(row)
        for key in (
            "generation_timestamp",
            "scheduled_delivery_timestamp",
            "actual_delivery_timestamp",
        ):
            try:
                d[key] = _parse(d.get(key))
            except ValueError:
                d[key] = None
        fields = VocabularyRecord.model_fields
        return VocabularyRecord(**{k: v for k, v in d.items() if k in fields})
