# sia-talk

A fast research prototype to quickly test **backchannels**, **turn-taking** and **interruptions**. More to come.

![avatar](avatar.png)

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
