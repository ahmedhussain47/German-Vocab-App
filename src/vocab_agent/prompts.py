"""Prompts and JSON schema for vocabulary generation."""

from __future__ import annotations

import random

from vocab_agent.models import WordCategory

TOPICS = [
    "Arbeitswelt und Beruf",
    "Bewerbung und Karriere",
    "Studium und Weiterbildung",
    "Umwelt und Klimaschutz",
    "Gesundheit und Ernährung",
    "Medien und Digitalisierung",
    "Politik und Gesellschaft",
    "Wirtschaft und Konsum",
    "Wohnen und Stadtleben",
    "Verkehr und Mobilität",
    "Wissenschaft und Technik",
    "Kultur und Freizeit",
    "Beziehungen und Kommunikation",
    "Migration und Integration",
    "Recht und Behörden",
    "Reisen und Tourismus",
    "Diskussion und Argumentation",
    "Formelle Korrespondenz",
]

SYSTEM_PROMPT = """You are an experienced teacher of German as a foreign language who prepares \
learners for B2 exams (Goethe-Zertifikat B2, telc Deutsch B2, TestDaF preparation).
You select genuinely useful, high-frequency vocabulary at CEFR level {level} and write \
natural, correct example sentences of the kind a native speaker would actually say or write.
You respond with JSON only."""

USER_PROMPT = """Select {count} NEW German vocabulary items for a learner at level {level}.

Mix (approximate counts across the batch):
- nouns: {n_noun}, verbs: {n_verb}, adjectives: {n_adj}, adverbs: {n_adv}
- connectors/conjunctions (e.g. "infolgedessen", "zumal"): {n_conn}
- verbs with fixed prepositions (e.g. "sich beziehen auf + Akk."): {n_prep}
- Nomen-Verb-Verbindungen (e.g. "in Frage kommen", "Kritik üben an"): {n_nvv}
- common collocations: {n_coll}
- idiomatic expressions in everyday use: {n_idiom}

Topic focus for this batch (spread items across them; some general items are fine): {topics}.
Register: mix professional, academic/formal, everyday conversation, and opinion/argumentation \
language as used in B2 exams.

Quality rules:
- Level {level}: no beginner words (A1-B1 like "Haus", "gehen", "schön"); no rare, archaic, \
regional or highly technical words.
- One word or fixed expression per item, in its dictionary form.
- "lemma": the base form without article, lowercase (e.g. "entscheidung", "sich beziehen auf").
- Nouns: put the article in "article" (der/die/das) and the plural form in "plural" \
(e.g. "die Entscheidungen", or "-" if no plural). "german" is the noun without article.
- Verbs: give the preposition in "prepositions" and the case in "cases" (e.g. "auf", \
"Akkusativ"); mention irregular forms or separability in "grammar" if relevant.
- Expressions/idioms/collocations: "grammar" is a brief usage note (register, when it is used).
- Connectors: "grammar" states the word order (e.g. "verb in second position after it").
- "example": one natural German sentence using the item, max 20 words, correct spelling, \
grammar, capitalisation and punctuation.
- "translation": accurate, natural English translation of the example.
- "meaning": concise English meaning (1-6 words, alternatives separated by " / ").
- "cefr_level": "{level}".
- Check every item for correct German spelling and grammar before answering.

Do NOT use any of these already-taught lemmas (or inflected forms of them):
{avoid}

Return a JSON object: {{"items": [ ... ]}} where each item has exactly these keys:
german, lemma, meaning, category, cefr_level, example, translation, grammar, article, plural, \
prepositions, cases.
"category" must be one of: {categories}.
Use null for article/plural/prepositions/cases when not applicable."""

JSON_ONLY_SUFFIX = (
    "\n\nOutput ONLY the raw JSON object. No markdown fences, no comments, no text before "
    "or after it."
)


def _mix(count: int) -> dict[str, int]:
    weights = {
        "n_noun": 0.20,
        "n_verb": 0.12,
        "n_adj": 0.12,
        "n_adv": 0.06,
        "n_conn": 0.10,
        "n_prep": 0.12,
        "n_nvv": 0.10,
        "n_coll": 0.10,
        "n_idiom": 0.08,
    }
    return {k: max(1, round(count * w)) for k, w in weights.items()}


def build_messages(
    count: int,
    level: str,
    avoid_lemmas: list[str],
    *,
    json_only_hint: bool = False,
    rng: random.Random | None = None,
) -> list[dict[str, str]]:
    rng = rng or random.Random()
    topics = ", ".join(rng.sample(TOPICS, 3))
    avoid = ", ".join(avoid_lemmas) if avoid_lemmas else "(none yet)"
    user = USER_PROMPT.format(
        count=count,
        level=level,
        topics=topics,
        avoid=avoid,
        categories=", ".join(c.value for c in WordCategory),
        **_mix(count),
    )
    if json_only_hint:
        user += JSON_ONLY_SUFFIX
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(level=level)},
        {"role": "user", "content": user},
    ]


def _nullable_str() -> dict:
    return {"type": ["string", "null"]}


VOCAB_JSON_SCHEMA: dict = {
    "name": "vocabulary_batch",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["items"],
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "german",
                        "lemma",
                        "meaning",
                        "category",
                        "cefr_level",
                        "example",
                        "translation",
                        "grammar",
                        "article",
                        "plural",
                        "prepositions",
                        "cases",
                    ],
                    "properties": {
                        "german": {"type": "string"},
                        "lemma": {"type": "string"},
                        "meaning": {"type": "string"},
                        "category": {"type": "string", "enum": [c.value for c in WordCategory]},
                        "cefr_level": {"type": "string"},
                        "example": {"type": "string"},
                        "translation": {"type": "string"},
                        "grammar": {"type": "string"},
                        "article": _nullable_str(),
                        "plural": _nullable_str(),
                        "prepositions": _nullable_str(),
                        "cases": _nullable_str(),
                    },
                },
            }
        },
    },
}
