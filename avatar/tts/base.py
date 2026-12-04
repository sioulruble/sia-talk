from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class TTSResult:
    audio_bytes: bytes
    audio_format: str       # "wav" | "mp3"
    sample_rate: int
    words: list[str]
    wtimes: list[float]     # ms
    wdurations: list[float] # ms


class BaseTTS(ABC):

    @abstractmethod
    async def synthesize(self, text: str, voice: str) -> TTSResult: ...

    @property
    @abstractmethod
    def voices(self) -> dict[str, str]: ...
