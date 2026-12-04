from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ASRResult:
    text: str
    language: str


class BaseASR(ABC):

    @abstractmethod
    async def transcribe(self, audio_bytes: bytes) -> ASRResult: ...
