# sia-talk

A fast research prototype to quickly test **backchannels**, **turn-taking** and **interruptions**. More to come.

<p align="center"><img src="assets/avatar.png" alt="avatar" width="360"></p>

## Stack

Built on [Pipecat](https://github.com/pipecat-ai/pipecat): Silero VAD detects speech, Parakeet MLX (or Whisper) transcribes it, an LLM (Groq or a local Ollama model) writes the reply, and Kokoro speaks it. A FastAPI server streams audio and word timings to a 3D [TalkingHead](https://github.com/met4citizen/TalkingHead) avatar with lipsync in the browser.

## Setup

```bash
uv sync
cp avatar/.env.example avatar/.env   # add your GROQ_API_KEY (or whichever provider key you use)
```

## Run

```bash
cd avatar
uv run server.py --pipecat   # hands-free: VAD → STT → Groq → Kokoro
uv run server.py             # basic: ASR → Ollama → Kokoro
```

Open http://127.0.0.1:8000

Pick the 3D avatar with `--avatar` (default: `woman1`):

```bash
uv run server.py --avatar edgar
uv run server.py --pipecat --avatar edgar
```

Avatars are listed in `AVATARS` at the top of `avatar/server.py`; their `.glb` files live in `avatar/static/avatars/`.

To plug in your own model (any OpenAI-compatible server: vLLM, Ollama, TGI...), set `LLM_PROVIDER=openai` in `avatar/.env`.
