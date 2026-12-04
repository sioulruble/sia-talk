import os
import sys
from dotenv import load_dotenv
from .base import BaseASR, ASRResult

load_dotenv()

# "parakeet" | "faster_whisper" — ou STT_ENGINE=whisper dans .env
# Hors Mac, Parakeet (MLX) n'existe pas : faster-whisper.
_default = "parakeet" if sys.platform == "darwin" else "whisper"
ACTIVE_ENGINE = "faster_whisper" if os.getenv("STT_ENGINE", _default) == "whisper" else "parakeet"

# "tiny" | "base" | "small" — base is a good tradeoff for 16GB
MODEL_SIZE = "base"   # multilingual — handles French proper nouns, place names
LANGUAGE   = "en"

# Primes Whisper to expect these words — add any domain-specific terms here
INITIAL_PROMPT = "Paris, Châtelet, Montmartre, Bastille, Louvre, Marais, Pigalle, Belleville"


def get_engine() -> BaseASR:
    if ACTIVE_ENGINE == "parakeet":
        from .parakeet_asr import ParakeetASR
        return ParakeetASR()
    if ACTIVE_ENGINE == "faster_whisper":
        from .faster_whisper_asr import FasterWhisperASR
        return FasterWhisperASR(model_size=MODEL_SIZE, language=LANGUAGE, initial_prompt=INITIAL_PROMPT)
    raise ValueError(f"unknown asr engine: {ACTIVE_ENGINE!r}")
