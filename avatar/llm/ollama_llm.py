import re
import ollama
from .base import BaseLLM, LLMResult, Message

SYSTEM_PROMPT = (
    "You are Sia, a warm and expressive conversational companion. "
    "Respond naturally with personality and genuine emotional tone. "
    "Be concise: 1-2 short sentences maximum. "
    "Never use emojis or markdown formatting. "
    "Reply in English. "
    "/no_think"
)

# Sentence boundary: punctuation followed by space or end of string
_SENTENCE_END = re.compile(r'(?<=[.!?])(?:\s|$)')

OPTIONS = {
    "num_ctx":     1024,   # small context window = fast
    "num_predict": 80,     # short replies = fast
    "temperature": 0.7,
}


class OllamaLLM(BaseLLM):

    def __init__(self, model: str = "llama3.2:3b", system: str = SYSTEM_PROMPT):
        self._model  = model
        self._system = system

    def _build_messages(self, history: list[Message], user_text: str) -> list[dict]:
        msgs = [{"role": "system", "content": self._system}]
        msgs += [{"role": m.role, "content": m.content} for m in history]
        msgs.append({"role": "user", "content": user_text})
        return msgs

    async def chat(self, history: list[Message], user_text: str) -> LLMResult:
        res    = await ollama.AsyncClient().chat(
            model=self._model,
            messages=self._build_messages(history, user_text),
            options=OPTIONS,
        )
        reply  = res.message.content.strip()
        return LLMResult(
            text    = reply,
            history = history + [Message("user", user_text), Message("assistant", reply)],
        )

    async def stream_sentences(self, history: list[Message], user_text: str):
        buffer = ""
        async for part in await ollama.AsyncClient().chat(
            model    = self._model,
            messages = self._build_messages(history, user_text),
            stream   = True,
            options  = OPTIONS,
        ):
            buffer += part.message.content

            # yield every complete sentence immediately
            while True:
                m = _SENTENCE_END.search(buffer)
                if not m:
                    break
                sentence = buffer[:m.start() + 1].strip()
                buffer   = buffer[m.end():]
                if sentence:
                    yield sentence

        if buffer.strip():
            yield buffer.strip()
