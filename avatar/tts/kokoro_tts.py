import asyncio
import io
import numpy as np
import soundfile as sf
from .base import BaseTTS, TTSResult

SAMPLE_RATE = 24000

VOICES = {
    "af_heart":   "heart — en-us ♀",
    "af_bella":   "bella — en-us ♀",
    "am_michael": "michael — en-us ♂",
    "bf_emma":    "emma — en-gb ♀",
    "bm_george":  "george — en-gb ♂",
}


class KokoroTTS(BaseTTS):

    def __init__(self):
        from kokoro import KPipeline
        self._pipeline = KPipeline(lang_code="a")

    @property
    def voices(self):
        return VOICES

    async def synthesize(self, text: str, voice: str) -> TTSResult:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._run, text, voice)

    def _run(self, text: str, voice: str) -> TTSResult:
        chunks = list(self._pipeline(text, voice=voice))
        audio  = np.concatenate([a for _, _, a in chunks])

        buf = io.BytesIO()
        sf.write(buf, audio, SAMPLE_RATE, format="WAV")

        words    = text.split()
        total_ms = len(audio) / SAMPLE_RATE * 1000
        step     = total_ms / max(len(words), 1)

        return TTSResult(
            audio_bytes  = buf.getvalue(),
            audio_format = "wav",
            sample_rate  = SAMPLE_RATE,
            words        = words,
            wtimes       = [i * step for i in range(len(words))],
            wdurations   = [step] * len(words),
        )
