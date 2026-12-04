import os
from openai import AsyncOpenAI
from .base import BaseTTS, TTSResult

VOICES = {
    "alloy":   "alloy",
    "echo":    "echo",
    "nova":    "nova",
    "shimmer": "shimmer",
}

# ~150 wpm estimate — replace with forced-aligner if you need precise lip sync
_MS_PER_WORD = 60_000 / 150


class OpenAITTS(BaseTTS):

    def __init__(self, model: str = "tts-1"):
        self._client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self._model  = model

    @property
    def voices(self):
        return VOICES

    async def synthesize(self, text: str, voice: str) -> TTSResult:
        response = await self._client.audio.speech.create(
            model=self._model, voice=voice, input=text, response_format="wav",
        )
        words = text.split()
        return TTSResult(
            audio_bytes  = response.content,
            audio_format = "wav",
            sample_rate  = 24000,
            words        = words,
            wtimes       = [i * _MS_PER_WORD for i in range(len(words))],
            wdurations   = [_MS_PER_WORD] * len(words),
        )
