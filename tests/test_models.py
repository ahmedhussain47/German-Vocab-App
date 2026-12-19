import pytest
from pydantic import ValidationError

from tests.conftest import make_item
from vocab_agent.models import VocabularyItem, WordCategory, normalize_lemma


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("die Entscheidung", "entscheidung"),
        ("Entscheidung (die, -en)", "entscheidung"),
        ("Entscheidung, -en", "entscheidung"),
        ("sich beziehen auf", "beziehen auf"),
        ("  DENNOCH ", "dennoch"),
        ("in Frage kommen", "in frage kommen"),
        ("„zumal“", "zumal"),
    ],
)
def test_normalize_lemma(raw, expected):
    assert normalize_lemma(raw) == expected


def test_valid_item_and_lemma_derived():
    item = VocabularyItem.model_validate(make_item("dennoch", lemma=""))
    assert item.lemma == "dennoch"
    assert item.category == WordCategory.ADVERB


@pytest.mark.parametrize(
    ("override", "why"),
    [
        ({"meaning": ""}, "empty meaning"),
        ({"example": ""}, "empty example"),
        ({"category": "banana"}, "bad category"),
        ({"cefr_level": "A1"}, "beginner level"),
        ({"example": "Das ist ein Beispiel ohne Punkt"}, "incomplete sentence"),
        ({"translation": "Das ist ein Beispiel mit x."}, "translation equals example"),
    ],
)
def test_invalid_items_rejected(override, why):
    raw = make_item("x", **override)
    if why == "translation equals example":
        raw["example"] = raw["translation"]
    with pytest.raises(ValidationError):
        VocabularyItem.model_validate(raw)


def test_missing_required_field_rejected():
    raw = make_item("dennoch")
    del raw["translation"]
    with pytest.raises(ValidationError):
        VocabularyItem.model_validate(raw)


def test_noun_requires_article():
    with pytest.raises(ValidationError):
        VocabularyItem.model_validate(make_item("Entscheidung", category="noun"))
    item = VocabularyItem.model_validate(
        make_item("Entscheidung", category="noun", article="Die", plural="die Entscheidungen")
    )
    assert item.article == "die"
    assert item.display_headword() == "die Entscheidung"


def test_category_alias():
    item = VocabularyItem.model_validate(make_item("zumal", category="Conjunction"))
    assert item.category == WordCategory.CONNECTOR


def test_telegram_html_format_and_order():
    item = VocabularyItem.model_validate(
        make_item(
            "dennoch",
            meaning="Nevertheless / Nonetheless",
            example="Es war schwierig. Dennoch haben wir es geschafft.",
            translation="It was difficult. Nevertheless, we managed it.",
            grammar="When dennoch is in first position, the finite verb comes next.",
        )
    )
    text = item.to_telegram_html()
    lines = text.splitlines()
    assert lines[0] == "🇩🇪 <b>dennoch</b>"
    assert lines[2] == "<b>Meaning:</b> Nevertheless / Nonetheless"
    assert "<b>Example:</b> Es war schwierig." in text
    assert "<b>Translation:</b>" in text
    assert "<b>Grammar:</b> When dennoch" in text


def test_telegram_html_escapes_special_characters():
    item = VocabularyItem.model_validate(
        make_item(
            "<b>&Co",
            meaning="a < b & c > d",
            example="Er sagte: <Hallo> & tschüss!",
            translation="He said: <hello> & bye!",
            grammar="use * _ [ ] ( ) ~ ` > # + - = | { } . !",
        )
    )
    text = item.to_telegram_html()
    assert "&lt;b&gt;&amp;Co" in text
    assert "a &lt; b &amp; c &gt; d" in text
    assert "<Hallo>" not in text
    # Only our own tags remain unescaped.
    stripped = text.replace("<b>", "").replace("</b>", "")
    assert "<" not in stripped and ">" not in stripped


def test_expressions_use_usage_label_and_noun_grammar_line():
    expr = VocabularyItem.model_validate(
        make_item("Kritik üben an", category="noun_verb_combination", grammar="formal")
    )
    assert "<b>Usage:</b> formal" in expr.to_telegram_html()
    verb = VocabularyItem.model_validate(
        make_item(
            "sich beziehen", category="preposition_verb", prepositions="auf", cases="Akkusativ"
        )
    )
    assert "Preposition: auf · Case: Akkusativ" in verb.to_telegram_html()
