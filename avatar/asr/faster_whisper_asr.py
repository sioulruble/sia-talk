import asyncio
import tempfile
import os
from .base import BaseASR, ASRResult

# model_size: "tiny" | "base" | "small" | "medium"
# language:   None = auto-detect | "fr" | "en" | ...


class FasterWhisperASR(BaseASR):

    def __init__(self, model_size: str = "base", language: str = "en", initial_prompt: str = ""):
        from faster_whisper import WhisperModel
        self._model          = WhisperModel(model_size, device="cpu", compute_type="int8")
        self._language       = language
        self._initial_prompt = initial_prompt

    async def transcribe(self, audio_bytes: bytes) -> ASRResult:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._run, audio_bytes)

    def _run(self, audio_bytes: bytes) -> ASRResult:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            path = f.name
        try:
            segments, info = self._model.transcribe(
                path,
                language       = self._language,
                initial_prompt = self._initial_prompt or None,
                beam_size      = 5,
            )
            text = " ".join(s.text.strip() for s in segments)
            print(f"[ASR] detected: {repr(text)}")
        except Exception as e:
            print(f"[ASR] error: {e}")
            raise
        finally:
            os.unlink(path)
        return ASRResult(text=text.strip(), language=info.language)
