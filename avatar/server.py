import warnings
warnings.filterwarnings("ignore")

import argparse
import base64
import re
import json as _json
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File, WebSocket
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
import uvicorn

from tts import get_engine as get_tts, BaseTTS
from asr import get_engine as get_asr, BaseASR
from llm import get_engine as get_llm, BaseLLM
from llm.base import Message

# "basic" | "pipecat" — choisi en ligne de commande (--basic / --pipecat)
PIPELINE = "basic"

# Avatars disponibles — choisi en ligne de commande (--avatar <nom>)
# "voices" : voix par défaut de l'avatar, par ordre de préférence (la première
# que le moteur TTS connaît est retenue : Kokoro, puis OpenAI).
AVATARS: dict[str, dict] = {
    "woman1": {"url": "/static/avatars/woman1.glb", "body": "F", "cameraView": "upper",
               "lipsyncLang": "en", "avatarMood": "neutral",
               "voices": ["af_heart", "nova"]},
    "edgar":  {"url": "/static/avatars/edgar.glb", "body": "M", "cameraView": "upper",
               "lipsyncLang": "en", "avatarMood": "neutral",
               "voices": ["am_michael", "echo"]},
}
AVATAR = "woman1"

tts_engine: BaseTTS = None
asr_engine: BaseASR = None
llm_engine: BaseLLM = None
history: list[Message] = []
pipecat_sessions: set = set()   # PipecatAvatarSession ouvertes (mode --pipecat)

_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001F9FF\U00002700-\U000027BF\U0000FE00-\U0000FE0F]+",
    flags=re.UNICODE,
)

_MOOD_KEYWORDS: dict[str, list[str]] = {
    "happy":   ["great", "wonderful", "love", "beautiful", "amazing", "fantastic", "glad",
                 "joy", "happy", "smile", "fun", "excited", "pleasure", "delight", "awesome",
                 "brilliant", "excellent", "perfect", "enjoy", "laugh", "celebrate", "congratul"],
    "sad":     ["sorry", "unfortunate", "sad", "disappoint", "regret", "miss", "unhappy",
                 "grief", "sorrow", "hurt", "tragic", "loss", "cry", "mourn", "heartbreak"],
    "angry":   ["angry", "furious", "outrage", "unacceptable", "ridiculous", "absurd",
                 "awful", "terrible", "stop", "enough", "never", "hate", "rude", "offensive"],
    "fear":    ["careful", "dangerous", "warning", "concern", "worry", "afraid", "scary",
                 "threat", "risk", "panic", "danger", "alarm", "caution", "dread"],
    "disgust": ["disgusting", "horrible", "gross", "revolting", "nasty", "inappropriate",
                 "wrong", "unpleasant", "disturbing", "unsettling"],
}

def avatar_voice(available) -> str:
    """Voix par défaut de l'avatar courant parmi celles du moteur TTS."""
    for v in AVATARS[AVATAR].get("voices", []):
        if v in available:
            return v
    return next(iter(available))


def available_voices():
    if PIPELINE == "pipecat":
        from tts.kokoro_tts import VOICES
        return VOICES
    return tts_engine.voices


def clean(text: str) -> str:
    return _EMOJI_RE.sub("", text).strip()

def detect_mood(text: str) -> str:
    lower = text.lower()
    for mood, keywords in _MOOD_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            return mood
    if "!" in text:
        return "happy"
    return "neutral"

def sse(data: dict) -> str:
    return f"data: {_json.dumps(data)}\n\n"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tts_engine, asr_engine, llm_engine
    print(f"[server] pipeline: {PIPELINE}, avatar: {AVATAR}")
    if PIPELINE == "pipecat":
        # La pipeline est créée à chaque connexion WebSocket (cf. /ws)
        import pipecat_pipeline  # noqa: F401 — échoue tôt si pipecat manque
        yield
        return
    tts_engine = get_tts()
    asr_engine = get_asr()
    llm_engine = get_llm()
    yield


app = FastAPI(lifespan=lifespan)


class TTSRequest(BaseModel):
    text: str
    voice: str = ""


@app.post("/api/tts")
async def tts(req: TTSRequest):
    if PIPELINE == "pipecat":
        raise HTTPException(409, "pipecat mode: send text over /ws")

    voice  = req.voice or avatar_voice(tts_engine.voices)
    result = await tts_engine.synthesize(req.text, voice)
    return {
        "audio_b64":    base64.b64encode(result.audio_bytes).decode(),
        "audio_format": result.audio_format,
        "words":        result.words,
        "wtimes":       result.wtimes,
        "wdurations":   result.wdurations,
    }


@app.post("/api/chat")
async def chat(audio: UploadFile = File(...)):
    global history
    audio_bytes = await audio.read()

    if PIPELINE == "pipecat":
        raise HTTPException(409, "pipecat mode: stream audio over /ws")

    async def stream():
        global history

        # ── ASR ──────────────────────────────────────────────────────
        yield sse({"step": "asr"})
        asr_result = await asr_engine.transcribe(audio_bytes)
        if not asr_result.text:
            yield sse({"done": True, "empty": True})
            return

        # ── LLM streaming → TTS per sentence ─────────────────────────
        # First sentence starts TTS before LLM is done = low latency
        yield sse({"step": "llm", "transcript": asr_result.text})

        voice        = avatar_voice(tts_engine.voices)
        full_reply   = []

        async for sentence in llm_engine.stream_sentences(history, asr_result.text):
            sentence = clean(sentence)
            mood     = detect_mood(sentence)
            if not sentence:
                continue

            full_reply.append(sentence)
            yield sse({"step": "tts"})

            tts_result = await tts_engine.synthesize(sentence, voice)
            yield sse({
                "chunk":         True,
                "mood":          mood,
                "response_part": sentence,
                "audio_b64":     base64.b64encode(tts_result.audio_bytes).decode(),
                "words":         tts_result.words,
                "wtimes":        tts_result.wtimes,
                "wdurations":    tts_result.wdurations,
            })

        full_text = " ".join(full_reply)
        history   = history + [
            Message("user",      asr_result.text),
            Message("assistant", full_text),
        ]
        yield sse({"done": True})

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.delete("/api/chat")
async def reset():
    global history
    history = []
    for session in pipecat_sessions:
        session.reset()
    return {"ok": True}


@app.get("/api/voices")
async def voices():
    return available_voices()


@app.get("/api/mode")
async def mode():
    return {"pipeline": PIPELINE}


@app.get("/api/avatar")
async def avatar():
    return {**AVATARS[AVATAR], "voice": avatar_voice(available_voices())}


@app.websocket("/ws")
async def ws_conversation(ws: WebSocket):
    """Mode --pipecat : micro en continu → pipeline Pipecat → événements JSON."""
    await ws.accept()
    if PIPELINE != "pipecat":
        await ws.close(code=1008, reason="server not started with --pipecat")
        return
    from pipecat_pipeline import PipecatAvatarSession
    session = PipecatAvatarSession(clean=clean, detect_mood=detect_mood,
                                   voice=avatar_voice(available_voices()))
    pipecat_sessions.add(session)
    try:
        await session.run(ws)
    finally:
        pipecat_sessions.discard(session)


@app.get("/")
async def root():
    # no-store : sinon le navigateur garde une ancienne page (mauvais mode)
    return FileResponse("static/index.html", headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="sia avatar server")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--basic", dest="pipeline", action="store_const", const="basic",
                      help="pipeline maison ASR → LLM → TTS (défaut)")
    mode.add_argument("--pipecat", dest="pipeline", action="store_const", const="pipecat",
                      help="pipeline Pipecat mains libres (VAD → Whisper MLX → Groq → Kokoro)")
    parser.set_defaults(pipeline="basic")
    parser.add_argument("--avatar", default="woman1", choices=sorted(AVATARS),
                        help="avatar 3D affiché (défaut : woman1)")
    args = parser.parse_args()
    PIPELINE, AVATAR = args.pipeline, args.avatar

    uvicorn.run(app, host="127.0.0.1", port=8000)
