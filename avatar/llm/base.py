from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import AsyncGenerator


@dataclass
class Message:
    role: str
    content: str


@dataclass
class LLMResult:
    text: str
    history: list[Message] = field(default_factory=list)


class BaseLLM(ABC):

    @abstractmethod
    async def chat(self, history: list[Message], user_text: str) -> LLMResult: ...

    @abstractmethod
    async def stream_sentences(
        self, history: list[Message], user_text: str
    ) -> AsyncGenerator[str, None]:
        """Yield complete sentences as they are generated."""
        ...
