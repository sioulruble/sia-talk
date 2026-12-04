import asyncio
import os
from collections.abc import AsyncGenerator
from typing import cast

import numpy as np
from loguru import logger
from typing_extensions import override

from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.piper.tts import PiperTTSService
from pipecat.services.whisper.stt import WhisperSTTServiceMLX
from pipecat.transcriptions.language import Language
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
from pipecat.turns.user_mute import AlwaysUserMuteStrategy
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.types import assert_given

from metrics_recorder import ConversationMetricsRecorder, TimedSileroVADAnalyzer


def _patch_mlx_whisper_model_cache() -> None:
    """`mlx_whisper.transcribe.ModelHolder` ne garde qu'UN SEUL modèle chargé
    en mémoire à la fois (cf. son code : `if cls.model is None or model_path
    != cls.model_path: cls.model = load_model(...)`). Or `LocalAgreementWhisperSTT`
    bascule à chaque énoncé entre `PARTIAL_PASS_MODEL` (passes partielles) et
    le modèle final des settings : sans ce patch, chaque bascule évince l'autre
    modèle et force un rechargement complet (poids + revérification HF Hub,
    d'où le "Fetching N files" à chaque prise de parole). On remplace son
    cache par un cache multi-clés (par modèle) pour garder les deux modèles
    chargés simultanément — mesuré : élimine le "Fetching" et réduit d'environ
    moitié la latence de passe à chaud (les deux modèles tiennent sans
    problème en mémoire unifiée sur Apple Silicon).
    """
    from mlx_whisper.load_models import load_model
    from mlx_whisper.transcribe import ModelHolder

    cache: dict[tuple[str, object], object] = {}

    def _get_model(cls, model_path, dtype):
        key = (model_path, dtype)
        if key not in cache:
            cache[key] = load_model(model_path, dtype=dtype)
        return cache[key]

    ModelHolder.get_model = classmethod(_get_model)


_patch_mlx_whisper_model_cache()

# ── Config ────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT  = "Tu es un assistant vocal concis. Réponds en 1-2 phrases maximum."
LLM_MODEL      = "openai/gpt-oss-20b"   # llama-3.1-8b-instant a été retiré par Groq en 2026
ASR_LANG       = Language.FR
SILENCE_SECS   = 0.5           # secondes de silence avant de couper l'énoncé
PIPER_VOICE    = "fr_FR-siwis-medium"   # voix française, téléchargée automatiquement

# LocalAgreement-N (streaming ASR, cf. LocalAgreementWhisperSTT plus bas)
COMMIT_N          = 2      # nb de passes Whisper qui doivent s'accorder pour valider un mot
PARTIAL_PASS_SECS = 0.5    # fréquence des passes Whisper pendant que l'utilisateur parle
# Modèle dédié aux passes partielles (streaming), distinct du modèle "final"
# passé dans les settings. Mesuré sur cette machine (3.77s de parole) :
# large-v3-turbo-q4 = RTF ~0.85 (à peine temps réel : des passes répétées
# s'empilent plus vite qu'elles ne finissent et RETARDENT le résultat au lieu
# de l'accélérer) contre RTF ~0.15 pour whisper-small-mlx (~6x temps réel),
# pour une précision équivalente sur ce test. On garde donc un petit modèle
# rapide pour le flux, et le modèle configuré par l'utilisateur (plus précis)
# uniquement pour la passe finale.
PARTIAL_PASS_MODEL = "mlx-community/whisper-small-mlx"


def _normalize_word(word: str) -> str:
    return word.strip().lower()


def _longest_common_word_prefix(word_lists: list[list[str]]) -> list[str]:
    """Plus long préfixe de mots (texte normalisé) commun à toutes les hypothèses."""
    if not word_lists:
        return []
    shortest_len = min(len(words) for words in word_lists)
    agreed = 0
    for i in range(shortest_len):
        tokens = {_normalize_word(words[i]) for words in word_lists}
        if len(tokens) != 1:
            break
        agreed += 1
    return word_lists[-1][:agreed]


class LocalAgreementWhisperSTT(WhisperSTTServiceMLX):
    """Whisper MLX "normal" (pas de biais de contexte) mais streamé façon
    LocalAgreement-N (cf. whisper_streaming / Ufal) :

    1. Pendant que l'utilisateur parle, on relance Whisper sur le buffer audio
       accumulé toutes les `PARTIAL_PASS_SECS`, avec un petit modèle rapide
       dédié (`partial_pass_model`, cf. PARTIAL_PASS_MODEL) plutôt que le
       modèle "final" des settings.
    2. On ne considère "stable" que le préfixe de mots resté identique sur
       les `COMMIT_N` dernières passes (`_longest_common_word_prefix`), et on
       émet la partie nouvellement stable en `InterimTranscriptionFrame`
       (affichage anticipé, pas encore figé).
    3. À la fin de l'énoncé, `run_stt` transcrit le buffer complet — intact,
       jamais tronqué — avec le modèle configuré par l'utilisateur, et livre
       ce résultat en `TranscriptionFrame` finalisée.

    Pourquoi l'audio n'est PAS purgé au fur et à mesure des commits (contr-
    airement au pseudo-code d'origine, qui voulait "borner la longueur passée
    à Whisper à chaque tour") : en test, couper l'audio pile à la fin d'un mot
    commité (via ses word-timestamps) et redonner ce buffer amputé à Whisper
    causait tantôt une répétition du mot juste commité, tantôt la perte pure
    et simple des 1-2 mots suivants — Whisper ne gère pas bien un extrait
    démarrant sans contexte/silence de tête. `initial_prompt` (biais de
    continuité) atténue la répétition mais pas la perte. Plutôt que composer
    "texte commité + reliquat transcrit séparément" (fragile, deux sources
    pouvant se chevaucher ou laisser un trou), la passe finale retranscrit
    donc TOUJOURS l'énoncé complet en un seul passage propre — exactement le
    comportement (fiable) de `WhisperSTTServiceMLX.run_stt` d'origine — et le
    modèle rapide sert uniquement à produire des mises à jour intermédiaires
    en revenant sur le buffer complet à chaque passe (RTF ~0.15 mesuré avec
    "whisper-small-mlx" sur cette machine : rejouer tout le buffer à chaque
    fois reste largement plus rapide que l'intervalle entre deux passes).

    Note — fin d'énoncé : le pseudo-code d'origine détecte la fin de tour via
    un modèle VAP (Voice Activity Projection, `p_endpoint`). Il n'y a pas de
    modèle VAP dans ce projet, donc on réutilise ici le VAD Silero déjà en
    place (`VADUserStoppedSpeakingFrame`, cf. `SILENCE_SECS`) comme proxy :
    la coupure est basée sur un silence détecté, pas sur une projection de fin
    de tour.
    """

    def __init__(
        self,
        *,
        commit_n: int = COMMIT_N,
        partial_pass_secs: float = PARTIAL_PASS_SECS,
        partial_pass_model: str = PARTIAL_PASS_MODEL,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._commit_n = commit_n
        self._partial_pass_secs = partial_pass_secs
        self._partial_pass_model = partial_pass_model
        self._history_hyps: list[list[str]] = []
        self._committed_word_count = 0
        self._bytes_per_sec = 0
        self._bytes_at_last_pass = 0
        self._pass_lock = asyncio.Lock()

    @override
    async def setup(self, setup):
        await super().setup(setup)
        self._bytes_per_sec = self.sample_rate * 2  # PCM 16 bits mono

    @override
    async def process_audio_frame(self, frame, direction: FrameDirection):
        await super().process_audio_frame(frame, direction)

        if not self._user_speaking or self._pass_lock.locked():
            return

        grown_secs = (len(self._audio_buffer) - self._bytes_at_last_pass) / self._bytes_per_sec
        if grown_secs >= self._partial_pass_secs:
            self._bytes_at_last_pass = len(self._audio_buffer)
            self.create_task(self._partial_pass())

    @override
    async def _handle_user_stopped_speaking(self, frame):
        # Attend la fin d'une éventuelle passe partielle en cours avant de
        # laisser la classe de base capturer/vider le buffer et lancer
        # `run_stt`, pour ne jamais lire le buffer pendant qu'une passe
        # partielle le lit aussi.
        async with self._pass_lock:
            await super()._handle_user_stopped_speaking(frame)

    async def _transcribe_text(self, audio: bytes, model_path: str) -> str:
        import mlx_whisper

        audio_float = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        temperature = assert_given(self._settings.temperature)
        language = cast("Language | None", assert_given(self._settings.language))

        chunk = await asyncio.to_thread(
            mlx_whisper.transcribe,
            audio_float,
            path_or_hf_repo=model_path,
            temperature=temperature,
            language=language,
        )

        no_speech_prob_threshold = assert_given(self._settings.no_speech_prob)
        text = ""
        for segment in cast("list[dict]", chunk.get("segments", [])):
            if segment.get("compression_ratio", None) == 0.5555555555555556:
                continue
            if (
                no_speech_prob_threshold is not None
                and segment.get("no_speech_prob", 0.0) < no_speech_prob_threshold
            ):
                text += f"{segment.get('text', '')} "
        return text.strip()

    async def _partial_pass(self):
        async with self._pass_lock:
            try:
                audio_snapshot = bytes(self._audio_buffer)
                text = await self._transcribe_text(audio_snapshot, self._partial_pass_model)
            except Exception as e:
                logger.warning(f"[LocalAgreement] passe partielle échouée : {e}")
                return

            words = text.split()
            self._history_hyps.append(words)
            if len(self._history_hyps) > self._commit_n:
                self._history_hyps.pop(0)
            if len(self._history_hyps) < self._commit_n:
                return

            stable = _longest_common_word_prefix(self._history_hyps)
            new_words = stable[self._committed_word_count :]
            if not new_words:
                return

            self._committed_word_count = len(stable)
            new_text = " ".join(new_words).strip()
            if new_text:
                logger.debug(f"[LocalAgreement] interim : [{new_text}]")
                language = cast("Language | None", assert_given(self._settings.language))
                await self.push_frame(
                    InterimTranscriptionFrame(new_text, self._user_id, time_now_iso8601(), language)
                )

    @override
    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        # Appelé uniquement depuis `_handle_user_stopped_speaking`, qui tient
        # déjà `self._pass_lock` le temps de cet appel : pas besoin de le
        # reprendre ici. `audio` est l'énoncé complet, intact (cf. docstring
        # de la classe : les passes partielles ne touchent jamais au buffer).
        try:
            await self.start_processing_metrics()

            final_model = assert_given(self._settings.model)
            if final_model is None:
                raise ValueError("Whisper model must be specified")
            final_text = await self._transcribe_text(audio, final_model) if audio else ""

            await self.stop_processing_metrics()

            if final_text:
                logger.debug(f"[LocalAgreement] final : [{final_text}]")
                language = cast("Language | None", assert_given(self._settings.language))
                yield TranscriptionFrame(final_text, self._user_id, time_now_iso8601(), language)

        except Exception as e:
            yield ErrorFrame(error=f"Unknown error occurred: {e}")

        finally:
            self._history_hyps.clear()
            self._committed_word_count = 0
            self._bytes_at_last_pass = 0


MIC_GATE_TAIL_SECS = 0.4  # laisse le temps à l'écho du haut-parleur de s'éteindre


class MicGate(FrameProcessor):
    """Coupe physiquement le micro pendant que le bot parle (+ une courte
    traîne après), pour empêcher la VAD/Whisper de capter et retranscrire la
    propre voix du bot renvoyée par le haut-parleur.

    L'``AlwaysUserMuteStrategy`` de l'agrégateur ne suffit pas seule : Whisper
    étant du STT segmenté, un segment démarré pendant que le bot parle peut se
    terminer (et être transcrit) *après* la fin du bot — donc après le
    démutage — et se retrouve alors accepté comme un vrai tour utilisateur.
    En jetant les ``InputAudioRawFrame`` ici, en amont de la VAD, ce segment
    d'écho n'est jamais capté du tout.
    """

    def __init__(self, tail_secs: float = MIC_GATE_TAIL_SECS):
        super().__init__()
        self._gated = False
        self._tail_secs = tail_secs
        self._unmute_task: asyncio.Task | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            if self._unmute_task:
                await self.cancel_task(self._unmute_task)
                self._unmute_task = None
            self._gated = True
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, BotStoppedSpeakingFrame):
            await self.push_frame(frame, direction)
            self._unmute_task = self.create_task(self._delayed_unmute())
            return

        if isinstance(frame, InputAudioRawFrame) and self._gated:
            return

        await self.push_frame(frame, direction)

    async def _delayed_unmute(self):
        await asyncio.sleep(self._tail_secs)
        self._gated = False
        self._unmute_task = None

    async def cleanup(self):
        if self._unmute_task:
            await self.cancel_task(self._unmute_task)
            self._unmute_task = None
        await super().cleanup()


async def main():
    # ── Transport audio (mic + haut-parleur) ──────────────────────────────────
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
        )
    )

    # ── Mesure des performances (temps/ressources par composant) ──────────────
    metrics_recorder = ConversationMetricsRecorder()

    # ── Coupure micro pendant que le bot parle (anti-écho) ────────────────────
    mic_gate = MicGate()

    # ── VAD (Silero) ──────────────────────────────────────────────────────────
    vad = VADProcessor(
        vad_analyzer=TimedSileroVADAnalyzer(
            metrics_recorder, params=VADParams(stop_secs=SILENCE_SECS)
        ),
    )

    # ── LLM (Groq) ───────────────────────────────────────────────────────────
    llm = GroqLLMService(
        api_key=os.getenv("GROQ_API_KEY"),
        settings=GroqLLMService.Settings(model=LLM_MODEL, max_completion_tokens=300),
    )

    # ── TTS (Piper — local, gratuit, pas d'API key) ──────────────────────────
    tts = PiperTTSService(voice_id=PIPER_VOICE)

    # ── Contexte de conversation (historique) ────────────────────────────────
    context = LLMContext(messages=[{"role": "system", "content": SYSTEM_PROMPT}])
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        # Coupe le micro pendant que le bot parle (sinon la VAD/Whisper
        # entendent la voix de Piper sortie par le haut-parleur et
        # déclenchent une fausse interruption : le bot "s'écoute" lui-même).
        user_params=LLMUserAggregatorParams(user_mute_strategies=[AlwaysUserMuteStrategy()]),
    )

    # ── STT (Whisper MLX normal, streamé en LocalAgreement-N) ────────────────
    stt = LocalAgreementWhisperSTT(
        settings=WhisperSTTServiceMLX.Settings(
            model="mlx-community/whisper-large-v3-turbo-q4",
            language=ASR_LANG,
        ),
    )

    metrics_recorder.register_component(stt, "STT")
    metrics_recorder.register_component(llm, "LLM")
    metrics_recorder.register_component(tts, "TTS")

    # ── Pipeline (ordre = flux des données) ──────────────────────────────────
    pipeline = Pipeline([
        transport.input(),       # micro → frames audio
        mic_gate,                # avale l'audio pendant que le bot parle
        vad,                     # frames audio → VADUserStarted/StoppedSpeakingFrame
        stt,                     # frames audio → texte
        user_aggregator,         # texte → message user dans le contexte
        llm,                     # contexte → tokens LLM
        tts,                     # tokens → frames audio TTS
        transport.output(),      # frames audio → haut-parleur
        assistant_aggregator,    # mémorise la réponse dans le contexte
    ])

    print("🎤 En écoute … (Ctrl-C pour quitter)")
    runner = PipelineRunner()
    task   = PipelineTask(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        observers=[metrics_recorder],
    )
    try:
        await runner.run(task)
    finally:
        run_dir = metrics_recorder.finalize()
        if run_dir:
            print(f"📊 Métriques de la conversation : {run_dir}/")


if __name__ == "__main__":
    asyncio.run(main())
