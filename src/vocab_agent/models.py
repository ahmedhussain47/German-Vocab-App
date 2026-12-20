"""Pydantic models, validation rules, lemma normalization and message formatting."""

from __future__ import annotations

import html
import re
import unicodedata
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator, model_validator


class WordCategory(StrEnum):
    NOUN = "noun"
    VERB = "verb"
    ADJECTIVE = "adjective"
    ADVERB = "adverb"
    CONNECTOR = "connector"
    PREPOSITION_VERB = "preposition_verb"
    NOUN_VERB_COMBINATION = "noun_verb_combination"
    COLLOCATION = "collocation"
    IDIOM = "idiom"
    EXPRESSION = "expression"


EXPRESSION_LIKE = {
    WordCategory.NOUN_VERB_COMBINATION,
    WordCategory.COLLOCATION,
    WordCategory.IDIOM,
    WordCategory.EXPRESSION,
}

_CATEGORY_ALIASES = {
    "conjunction": WordCategory.CONNECTOR,
    "connective": WordCategory.CONNECTOR,
    "verb_with_preposition": WordCategory.PREPOSITION_VERB,
    "prepositional_verb": WordCategory.PREPOSITION_VERB,
    "nomen_verb_verbindung": WordCategory.NOUN_VERB_COMBINATION,
    "nomen-verb-verbindung": WordCategory.NOUN_VERB_COMBINATION,
    "idiomatic_expression": WordCategory.IDIOM,
}


class DeliveryStatus(StrEnum):
    PENDING = "pending"
    SENDING = "sending"  # claimed by a sender; reset to uncertain if the process dies mid-send
    DELIVERED = "delivered"
    FAILED = "failed"  # Telegram definitively rejected the message
    UNCERTAIN = "uncertain"  # ambiguous error: may have arrived; never resent


_ARTICLES = ("der ", "die ", "das ")
_LEADING_STRIP = ("sich ", "etw. ", "etwas ", "jdn. ", "jdm. ", "jemanden ", "jemandem ")


def normalize_lemma(text: str) -> str:
    """Normalize a word/expression for duplicate detection.

    Lowercases, NFC-normalizes, drops articles, reflexive 'sich', parenthetical
    notes, plural suffix notation and punctuation. 'die Entscheidung' and
    'Entscheidung (die, -en)' both become 'entscheidung'.
    """
    s = unicodedata.normalize("NFC", text).strip().lower()
    s = re.sub(r"\(.*?\)", " ", s)  # parenthetical notes
    s = s.split(",")[0]  # "Entscheidung, -en" -> "Entscheidung"
    s = re.sub(r"[\"'„“”‚‘’.!?;:]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    changed = True
    while changed:
        changed = False
        for prefix in _ARTICLES + _LEADING_STRIP:
            if s.startswith(prefix) and len(s) > len(prefix):
                s = s[len(prefix) :].strip()
                changed = True
    return s


class VocabularyItem(BaseModel):
    """One validated vocabulary item as produced by the LLM."""

    german: str = Field(min_length=1, max_length=80)
    lemma: str = ""
    meaning: str = Field(min_length=1, max_length=160)
    category: WordCategory
    cefr_level: str = "B2"
    example: str = Field(min_length=8, max_length=300)
    translation: str = Field(min_length=5, max_length=300)
    grammar: str = Field(default="", max_length=300)
    article: str | None = None
    plural: str | None = None
    prepositions: str | None = None
    cases: str | None = None

    @field_validator("category", mode="before")
    @classmethod
    def _category(cls, v: object) -> object:
        if isinstance(v, str):
            key = v.strip().lower().replace(" ", "_")
            return _CATEGORY_ALIASES.get(key, key)
        return v

    @field_validator(
        "german", "meaning", "example", "translation", "grammar", "cefr_level", mode="before"
    )
    @classmethod
    def _strip(cls, v: object) -> object:
        return v.strip() if isinstance(v, str) else ("" if v is None else v)

    @field_validator("article", "plural", "prepositions", "cases", mode="before")
    @classmethod
    def _optional(cls, v: object) -> object:
        if v is None:
            return None
        s = str(v).strip()
        return None if s.lower() in {"", "-", "none", "null", "n/a"} else s

    @field_validator("cefr_level")
    @classmethod
    def _cefr(cls, v: str) -> str:
        v = v.upper() or "B2"
        if v not in {"B1", "B2", "C1"}:
            msg = f"CEFR level {v!r} is outside the B2 target range"
            raise ValueError(msg)
        return v

    @model_validator(mode="after")
    def _checks(self) -> VocabularyItem:
        self.lemma = normalize_lemma(self.lemma or self.german)
        if not self.lemma:
            msg = "empty lemma"
            raise ValueError(msg)
        if len(self.german.split()) > 9:
            msg = "German entry too long to be a word or expression"
            raise ValueError(msg)
        if self.example.strip().lower() == self.translation.strip().lower():
            msg = "translation identical to example"
            raise ValueError(msg)
        if self.example[-1] not in '.!?…"“”»«':
            msg = "example is not a complete sentence"
            raise ValueError(msg)
        if self.category == WordCategory.NOUN:
            art = (self.article or "").lower()
            if art not in {"der", "die", "das"}:
                first = self.german.split()[0].lower()
                if first in {"der", "die", "das"}:
                    self.article = first
                else:
                    msg = "noun without valid article (der/die/das)"
                    raise ValueError(msg)
            else:
                self.article = art
        return self

    # ---- Telegram formatting ------------------------------------------
    def display_headword(self) -> str:
        if self.category == WordCategory.NOUN and self.article:
            words = self.german.split()
            if words[0].lower() not in {"der", "die", "das"}:
                return f"{self.article} {self.german}"
        return self.german

    def grammar_line(self) -> str:
        parts: list[str] = []
        if self.category == WordCategory.NOUN:
            if self.article:
                parts.append(f"Article: {self.article}")
            if self.plural:
                parts.append(f"Plural: {self.plural}")
        if self.prepositions:
            parts.append(f"Preposition: {self.prepositions}")
        if self.cases:
            parts.append(f"Case: {self.cases}")
        head = " · ".join(parts)
        if self.grammar and head:
            return f"{head}. {self.grammar}"
        return head or self.grammar

    def to_telegram_html(self) -> str:
        """Render as Telegram HTML. All dynamic text is escaped."""
        e = html.escape
        label = "Usage" if self.category in EXPRESSION_LIKE else "Grammar"
        lines = [
            f"🇩🇪 <b>{e(self.display_headword())}</b>",
            "",
            f"<b>Meaning:</b> {e(self.meaning)}",
            "",
            f"<b>Example:</b> {e(self.example)}",
            "",
            f"<b>Translation:</b> {e(self.translation)}",
        ]
        grammar = self.grammar_line()
        if grammar:
            lines += ["", f"<b>{label}:</b> {e(grammar)}"]
        return "\n".join(lines)


class VocabularyRecord(BaseModel):
    """A row of the vocabulary table."""

    id: int | None = None
    vocabulary_id: str
    german: str
    lemma: str
    meaning: str
    category: str
    cefr_level: str = "B2"
    german_example: str
    english_translation: str
    grammatical_info: str | None = None
    article: str | None = None
    plural: str | None = None
    prepositions: str | None = None
    cases: str | None = None
    generation_timestamp: datetime | None = None
    scheduled_delivery_timestamp: datetime | None = None
    actual_delivery_timestamp: datetime | None = None
    telegram_message_id: int | None = None
    delivery_status: str = DeliveryStatus.PENDING
    llm_model: str | None = None
    priority: int = 0

    def to_item(self) -> VocabularyItem:
        return VocabularyItem.model_construct(
            german=self.german,
            lemma=self.lemma,
            meaning=self.meaning,
            category=WordCategory(self.category)
            if self.category in set(WordCategory)
            else WordCategory.EXPRESSION,
            cefr_level=self.cefr_level,
            example=self.german_example,
            translation=self.english_translation,
            grammar=self.grammatical_info or "",
            article=self.article,
            plural=self.plural,
            prepositions=self.prepositions,
            cases=self.cases,
        )


class QueueStats(BaseModel):
    pending: int = 0
    delivered_today: int = 0
    delivered_total: int = 0
    failed: int = 0
    uncertain: int = 0
    by_category: dict[str, int] = Field(default_factory=dict)
