from .base import BaseLLM, LLMResult, Message

# "ollama"
ACTIVE_ENGINE = "ollama"
OLLAMA_MODEL  = "llama3.2:3b"


def get_engine() -> BaseLLM:
    if ACTIVE_ENGINE == "ollama":
        from .ollama_llm import OllamaLLM
        return OllamaLLM(model=OLLAMA_MODEL)
    raise ValueError(f"unknown llm engine: {ACTIVE_ENGINE!r}")
