from .base import BaseTTS, TTSResult

# "kokoro" | "openai" | "speechlm"
ACTIVE_ENGINE = "kokoro"


def get_engine() -> BaseTTS:
    if ACTIVE_ENGINE == "kokoro":
        from .kokoro_tts import KokoroTTS
        return KokoroTTS()
    elif ACTIVE_ENGINE == "openai":
        from .openai_tts import OpenAITTS
        return OpenAITTS()
    elif ACTIVE_ENGINE == "speechlm":
        from .speechlm import SpeechLMTTS
        return SpeechLMTTS()
    raise ValueError(f"unknown engine: {ACTIVE_ENGINE!r}")
