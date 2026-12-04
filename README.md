# sia-talk

A fast research prototype to quickly test **backchannels**, **turn-taking** and **interruptions**. More to come.

<p align="center"><img src="avatar.png" alt="avatar" width="360"></p>

## Stack

| Block | Tools |
|---|---|
| Orchestration | [Pipecat](https://github.com/pipecat-ai/pipecat) |
| VAD | Silero |
| STT | Parakeet MLX (default), Whisper MLX, faster-whisper |
| LLM | Groq (`--pipecat`), Ollama (`--basic`) |
| TTS | Kokoro |
| Avatar | [TalkingHead](https://github.com/met4citizen/TalkingHead) + three.js, word-level lipsync |
| Server | FastAPI (WebSocket / SSE) |

## Setup

```bash
uv sync
cp avatar/.env.example avatar/.env   # add your GROQ_API_KEY
```

## Run

```bash
cd avatar
uv run server.py --pipecat   # hands-free: VAD → STT → Groq → Kokoro
uv run server.py             # basic: ASR → Ollama → Kokoro
```

Open http://127.0.0.1:8000
