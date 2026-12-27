"""Pipeline Pipecat pour l'avatar (mode --pipecat) — conversation mains libres.

Comme ``test/pipeline_pipecat.py`` : le micro tourne en continu, la VAD
Silero détecte quand l'utilisateur parle / a fini, et l'avatar répond tout
seul. Le navigateur stream le micro (PCM 16 kHz mono) sur un WebSocket ;
la pipeline renvoie sur ce même WebSocket des événements JSON (même format
que le SSE du mode --basic : une phrase = un chunk audio + mots/timings pour
le lipsync TalkingHead).

    WebSocket (PCM) → VAD (Silero) → STT (Parakeet/Whisper MLX) → user_aggregator
      → LLM (Groq) → TTS (Kokoro) → SpeechTap → assistant_aggregator
                                        │
                                        └→ WebSocket (JSON)

L'anti-écho (équivalent du ``MicGate`` de pipeline_pipecat.py) est fait côté
navigateur : c'est lui qui joue l'audio, donc lui qui sait quand l'avatar
parle ; il n'envoie pas le micro pendant ce temps (+ une courte traîne).
"""

import asyncio
import base64
import io
import json
import os
import sys
from collections.abc import AsyncGenerator, Callable

import numpy as np
import soundfile as sf
from dotenv import load_dotenv
from fastapi import WebSocket
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.whisper.stt import WhisperSTTService, WhisperSTTServiceMLX
from pipecat.transcriptions.language import Language

from llm.ollama_llm import SYSTEM_PROMPT
from tts.kokoro_tts import VOICES

load_dotenv()   # GROQ_API_KEY, GROQ_MODEL (cf. pipecat-backchannel/examples/.env)

# ── Config ────────────────────────────────────────────────────────────────────
# STT : "parakeet" (NVIDIA Parakeet TDT 0.6B v3) | "whisper" — ou STT_ENGINE=whisper dans .env
# Hors Mac (pas de MLX) : Whisper via faster-whisper, quel que soit STT_ENGINE.
IS_MAC        = sys.platform == "darwin"
STT_ENGINE    = os.getenv("STT_ENGINE", "parakeet") if IS_MAC else "whisper"
STT_MODEL     = "mlx-community/whisper-large-v3-turbo-q4"   # Mac, si STT_ENGINE=whisper
STT_MODEL_CPU = os.getenv("WHISPER_MODEL", "small")         # Windows / Linux (faster-whisper)
# LLM : "groq" (défaut) | "openai" = n'importe quel serveur compatible OpenAI
# (vLLM, Ollama, TGI, LM Studio… ex. un modèle sur le cluster d'un labo)
LLM_PROVIDER  = os.getenv("LLM_PROVIDER", "groq")
GROQ_MODEL    = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
LANGUAGE      = Language.EN
VOICE         = next(iter(VOICES))
IN_RATE       = 16_000     # le navigateur envoie du PCM 16 bits, 16 kHz mono
SILENCE_SECS  = 0.5        # secondes de silence avant de couper l'énoncé


def _pcm16_to_wav(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.frombuffer(pcm, dtype=np.int16), rate, format="WAV")
    return buf.getvalue()


class EventBridge:
    """Événements de la pipeline → queue → WebSocket."""

    def __init__(self):
        self.events: asyncio.Queue[dict] = asyncio.Queue()

    def emit(self, event: dict):
        self.events.put_nowait(event)


class AvatarSTTMixin:
    """STT qui signale la transcription (ou son absence) au frontend.

    La transcription tourne après que ``VADUserStoppedSpeakingFrame`` est
    reparti en aval : seul ``run_stt`` sait si l'énoncé était vide.
    """

    def __init__(self, bridge: EventBridge, **kwargs):
        super().__init__(**kwargs)
        self._bridge = bridge

    async def _handle_user_stopped_speaking(self, frame: VADUserStoppedSpeakingFrame):
        self._bridge.emit({"step": "asr"})
        await super()._handle_user_stopped_speaking(frame)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        transcript = ""
        async for frame in super().run_stt(audio):
            if isinstance(frame, TranscriptionFrame):
                transcript += frame.text
            yield frame
        transcript = transcript.strip()
        if transcript:
            self._bridge.emit({"step": "llm", "transcript": transcript})
        else:
            self._bridge.emit({"done": True, "empty": True})


class AvatarWhisperSTT(AvatarSTTMixin, WhisperSTTServiceMLX):
    pass


class AvatarWhisperCPUSTT(AvatarSTTMixin, WhisperSTTService):
    pass


def _make_stt(bridge: "EventBridge"):
    if not IS_MAC:
        return AvatarWhisperCPUSTT(
            bridge, settings=WhisperSTTService.Settings(model=STT_MODEL_CPU, language=LANGUAGE),
        )
    if STT_ENGINE == "whisper":
        return AvatarWhisperSTT(
            bridge, settings=WhisperSTTServiceMLX.Settings(model=STT_MODEL, language=LANGUAGE),
        )
    from asr.parakeet_stt import ParakeetSTTServiceMLX   # MLX : Mac uniquement

    class AvatarParakeetSTT(AvatarSTTMixin, ParakeetSTTServiceMLX):
        pass

    return AvatarParakeetSTT(bridge)


def _make_llm():
    if LLM_PROVIDER == "openai":
        from pipecat.services.openai.llm import OpenAILLMService
        return OpenAILLMService(
            api_key=os.getenv("LLM_API_KEY") or "none",
            base_url=os.getenv("LLM_BASE_URL"),
            settings=OpenAILLMService.Settings(model=os.getenv("LLM_MODEL")),
        )
    from pipecat.services.groq.llm import GroqLLMService
    return GroqLLMService(
        api_key=os.getenv("GROQ_API_KEY"),
        settings=GroqLLMService.Settings(model=GROQ_MODEL),
    )


class SpeechTap(FrameProcessor):
    """Juste après le TTS : découpe l'audio en un chunk par phrase, et signale
    la fin de la réponse.

    Kokoro ouvre un seul contexte audio (TTSStarted/TTSStopped) par réponse,
    mais pousse un ``TTSTextFrame`` juste après l'audio de chaque phrase :
    c'est lui qui délimite les chunks, pour que l'avatar commence à parler
    dès la première phrase. Le TTS retient ``LLMFullResponseEndFrame`` jusqu'à
    la fin de son contexte audio ; un ``TTSSpeakFrame`` (texte direct) n'a,
    lui, pas de réponse LLM autour.
    """

    def __init__(self, bridge: EventBridge, clean: Callable[[str], str], detect_mood: Callable[[str], str]):
        super().__init__()
        self._bridge = bridge
        self._clean = clean
        self._detect_mood = detect_mood
        self._tts_open = False
        self._llm_active = False
        self._reset()

    def _reset(self):
        self._audio = bytearray()
        self._rate = 0

    def _flush(self, text: str):
        sentence = self._clean(text)
        if self._audio and sentence:
            words    = sentence.split()
            total_ms = len(self._audio) / 2 / self._rate * 1000
            step     = total_ms / max(len(words), 1)
            self._bridge.emit({"step": "tts"})
            self._bridge.emit({
                "chunk":         True,
                "mood":          self._detect_mood(sentence),
                "response_part": sentence,
                "audio_b64":     base64.b64encode(_pcm16_to_wav(bytes(self._audio), self._rate)).decode(),
                "words":         words,
                "wtimes":        [i * step for i in range(len(words))],
                "wdurations":    [step] * len(words),
            })
        self._reset()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, InterruptionFrame):
            # L'utilisateur reprend la parole : la réponse en cours est annulée
            self._tts_open = False
            self._llm_active = False
            self._reset()
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._llm_active = True
        elif isinstance(frame, TTSStartedFrame):
            self._tts_open = True
            self._reset()
        elif isinstance(frame, TTSAudioRawFrame):
            self._audio += frame.audio
            self._rate = frame.sample_rate
        elif isinstance(frame, TTSTextFrame):
            self._flush(frame.text)
        elif isinstance(frame, TTSStoppedFrame):
            self._tts_open = False
            if not self._llm_active:
                self._bridge.emit({"done": True})
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._llm_active = False
            if not self._tts_open:
                self._bridge.emit({"done": True})

        await self.push_frame(frame, direction)


class PipecatAvatarSession:
    """Une conversation = une connexion WebSocket = une pipeline Pipecat."""

    def __init__(self, clean: Callable[[str], str], detect_mood: Callable[[str], str],
                 voice: str = VOICE):
        self._bridge = EventBridge()

        # ── VAD (Silero) ──────────────────────────────────────────────────────
        vad = VADProcessor(vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=SILENCE_SECS)))

        # ── STT (Mac : Parakeet / Whisper MLX ; sinon faster-whisper) ─────────
        stt = _make_stt(self._bridge)

        # ── LLM (Groq, ou serveur compatible OpenAI, cf. LLM_PROVIDER) ───────
        llm = _make_llm()

        # ── TTS (Kokoro) ──────────────────────────────────────────────────────
        tts = KokoroTTSService(settings=KokoroTTSService.Settings(voice=voice, language=LANGUAGE))

        # ── Contexte de conversation (historique) ─────────────────────────────
        self._context = LLMContext(messages=self._initial_messages())
        user_aggregator, assistant_aggregator = LLMContextAggregatorPair(self._context)

        # ── Pipeline (ordre = flux des données) ───────────────────────────────
        pipeline = Pipeline([
            vad,                     # audio → VADUserStarted/StoppedSpeakingFrame
            stt,                     # audio → texte (+ événement "transcript")
            user_aggregator,         # texte → message user dans le contexte
            llm,                     # contexte → tokens
            tts,                     # tokens → audio
            SpeechTap(self._bridge, clean, detect_mood),  # audio → événements "chunk"
            assistant_aggregator,    # mémorise la réponse dans le contexte
        ])
        self._task = PipelineTask(
            pipeline,
            params=PipelineParams(audio_in_sample_rate=IN_RATE),
            idle_timeout_secs=None,
        )
        self._runner = PipelineRunner(handle_sigint=False)

    @staticmethod
    def _initial_messages() -> list[dict]:
        return [{"role": "system", "content": SYSTEM_PROMPT}]

    def reset(self):
        self._context.set_messages(self._initial_messages())

    async def _send_events(self, ws: WebSocket):
        while True:
            await ws.send_json(await self._bridge.events.get())

    async def run(self, ws: WebSocket):
        """Tourne jusqu'à la déconnexion du navigateur.

        Messages entrants : binaire = PCM micro ; texte JSON
        ``{"type": "speak", "text": ...}`` = faire dire un texte (champ texte).
        """
        run_task  = asyncio.create_task(self._runner.run(self._task))
        send_task = asyncio.create_task(self._send_events(ws))
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    await self._task.queue_frame(
                        InputAudioRawFrame(audio=msg["bytes"], sample_rate=IN_RATE, num_channels=1)
                    )
                elif msg.get("text"):
                    data = json.loads(msg["text"])
                    text = data.get("text", "").strip()
                    if data.get("type") == "speak" and text:
                        await self._task.queue_frame(TTSSpeakFrame(text, append_to_context=False))
        finally:
            send_task.cancel()
            await self._task.cancel()
            await run_task
            logger.info("[pipecat] session ended")
