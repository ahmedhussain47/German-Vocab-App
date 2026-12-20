"""Pronunciation audio: an offline German voice (Piper) rendered to a Telegram voice note.

Optional: needs the `tts` extra (piper-tts, soundfile, numpy) and a downloaded voice model.
Everything here fails soft: if anything is missing or breaks, `ogg_for` returns None and the
word is delivered as text only.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

from vocab_agent.models import VocabularyItem, WordCategory

logger = logging.getLogger(__name__)

OPUS_RATE = 48000  # Opus only accepts 8/12/16/24/48 kHz; Piper voices are usually 22.05 kHz
LENGTH_SCALE = 1.15  # a little slower than normal speech, for learners
PAUSE_SECONDS = 0.6  # between the word and the example sentence


def spoken_text(item: VocabularyItem) -> str:
    """What the voice reads: the headword (with article for nouns), then the example."""
    head = item.display_headword()
    if item.category == WordCategory.NOUN and " / " in head:
        head = head.split(" / ")[0]  # "der Kommilitone / die Kommilitonin" -> first form
    return f"{head}.\n{item.example}"


class Pronouncer:
    def __init__(self, voice_path: str | Path):
        self.voice_path = Path(voice_path)
        self._voice = None
        self._failed = False

    def available(self) -> bool:
        return not self._failed and self.voice_path.is_file()

    def _load(self):
        if self._voice is None:
            from piper_tts import PiperVoice

            self._voice = PiperVoice.load(str(self.voice_path))
        return self._voice

    def ogg_for(self, item: VocabularyItem) -> bytes | None:
        """OGG/Opus bytes reading the word and its example, or None if audio is unavailable."""
        if not self.available():
            return None
        try:
            import numpy as np
            import soundfile as sf
            from piper_tts import SynthesisConfig

            voice = self._load()
            config = SynthesisConfig(length_scale=LENGTH_SCALE, sentence_silence=PAUSE_SECONDS)
            chunks = list(voice.synthesize(spoken_text(item), syn_config=config))
            if not chunks:
                return None
            rate = chunks[0].sample_rate
            audio = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
            if rate != OPUS_RATE:  # linear resampling is plenty for speech
                n = round(len(audio) * OPUS_RATE / rate)
                audio = np.interp(
                    np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio
                ).astype(np.float32)
            buf = io.BytesIO()
            sf.write(buf, audio, OPUS_RATE, format="OGG", subtype="OPUS")
            return buf.getvalue()
        except Exception:
            # Missing packages or a broken model: disable audio for this run, keep sending text.
            logger.exception("Pronunciation audio failed; sending text only")
            self._failed = True
            return None
