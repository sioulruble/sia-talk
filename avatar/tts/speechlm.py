"""
Plug your SpeechLM here — implement synthesize() and return a TTSResult.
Everything else (server, frontend) stays unchanged.
"""
from .base import BaseTTS, TTSResult


class SpeechLMTTS(BaseTTS):

    def __init__(self):
        raise NotImplementedError("configure your model in speechlm.py")

    @property
    def voices(self):
        return {"default": "default"}

    async def synthesize(self, text: str, voice: str) -> TTSResult:
        raise NotImplementedError
