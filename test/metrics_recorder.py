#!/usr/bin/env python3
"""
Outil de mesure des performances du pipeline vocal (temps / ressources par
composant : VAD, STT, LLM, TTS).

Usage dans pipeline_pipecat.py :

    from metrics_recorder import ConversationMetricsRecorder, TimedSileroVADAnalyzer

    recorder = ConversationMetricsRecorder()
    vad = VADProcessor(vad_analyzer=TimedSileroVADAnalyzer(recorder, params=...))
    ...
    task = PipelineTask(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        observers=[recorder],
    )
    await runner.run(task)
    recorder.finalize()   # écrit summary.txt + metrics.png dans un dossier horodaté

Pipecat émet nativement des `MetricsFrame` (TTFB, temps de traitement, usage
tokens/audio/caractères) pour les services IA (STT/LLM/TTS) quand
`enable_metrics`/`enable_usage_metrics` sont activés — ce module les capte via
un `BaseObserver`. La VAD Silero n'est pas un "service" et n'émet aucun
MetricsFrame : `TimedSileroVADAnalyzer` mesure donc elle-même le temps
d'inférence de chaque appel et le transmet au recorder.
"""

import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
)
from pipecat.metrics.metrics import (
    LLMUsageMetricsData,
    MetricsData,
    ProcessingMetricsData,
    STTUsageMetricsData,
    TTFAMetricsData,
    TTFATMetricsData,
    TTFBMetricsData,
    TTSUsageMetricsData,
    TurnMetricsData,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed


@dataclass
class TurnRecord:
    """Un tour de conversation : ce que dit l'utilisateur, ce que répond le
    bot, et les ressources consommées par chaque composant pour ce tour."""

    index: int
    user_text: str = ""
    bot_text: str = ""
    started_at: float = 0.0
    ended_at: float | None = None

    stt_ttfb: float | None = None
    stt_processing: float | None = None
    stt_audio_seconds: float = 0.0

    llm_ttfb: float | None = None
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_total_tokens: int = 0

    tts_ttfb: float | None = None
    tts_characters: int = 0

    vad_inferences: int = 0
    vad_time_ms: float = 0.0

    @property
    def total_latency(self) -> float | None:
        """Temps entre la transcription du message utilisateur et la fin de
        la réponse parlée du bot (None si le tour n'est pas terminé)."""
        if self.ended_at is None:
            return None
        return self.ended_at - self.started_at


@dataclass
class _ComponentStats:
    ttfb: list[float] = field(default_factory=list)
    processing: list[float] = field(default_factory=list)
    llm_calls: int = 0
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_total_tokens: int = 0
    stt_audio_seconds: float = 0.0
    tts_characters: int = 0
    turn_predictions: int = 0
    turn_complete: int = 0


class TimedSileroVADAnalyzer(SileroVADAnalyzer):
    """SileroVADAnalyzer qui chronomètre chaque inférence et l'envoie au
    ConversationMetricsRecorder (la VAD n'émet pas de MetricsFrame native)."""

    def __init__(self, recorder: "ConversationMetricsRecorder", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._recorder = recorder

    def voice_confidence(self, buffer) -> float:
        start = time.perf_counter()
        result = super().voice_confidence(buffer)
        self._recorder.record_vad_inference(time.perf_counter() - start)
        return result


class ConversationMetricsRecorder(BaseObserver):
    """Observer Pipecat qui collecte les métriques de chaque composant
    (VAD, STT, LLM, TTS) et les exporte (texte + graphique) en fin de
    conversation via `finalize()`."""

    def __init__(self, output_dir: str = "metrics_runs", **kwargs):
        super().__init__(**kwargs)
        self._output_root = Path(output_dir)
        self._started_at = time.monotonic()
        self._by_component: dict[str, _ComponentStats] = defaultdict(_ComponentStats)
        self._vad_inference_times_ms: list[float] = []
        self._seen_frame_ids: set[int] = set()

        # ── Historique tour par tour ──────────────────────────────────
        self._component_category: dict[str, str] = {}  # str(processor) -> "STT"/"LLM"/"TTS"
        self._turns: list[TurnRecord] = []
        self._current_turn: TurnRecord | None = None
        self._turn_counter = 0
        self._pending_vad_times_ms: list[float] = []
        self._seen_transcription_ids: set[int] = set()
        self._seen_llm_text_ids: set[int] = set()
        self._current_llm_text_parts: list[str] = []

    def register_component(self, processor, category: str):
        """Associe un processeur (stt/llm/tts) à une catégorie pour pouvoir
        rattacher ses métriques (TTFB, usage...) au bon tour de conversation.
        `category` : "STT", "LLM" ou "TTS"."""
        self._component_category[str(processor)] = category

    # ── Hook VAD ────────────────────────────────────────────────────────
    def record_vad_inference(self, elapsed_seconds: float):
        ms = elapsed_seconds * 1000
        self._vad_inference_times_ms.append(ms)
        self._pending_vad_times_ms.append(ms)

    # ── Observer Pipecat ──────────────────────────────────────────────
    async def on_push_frame(self, data: FramePushed):
        frame = data.frame

        if isinstance(frame, TranscriptionFrame):
            if frame.id in self._seen_transcription_ids:
                return
            self._seen_transcription_ids.add(frame.id)
            self._start_new_turn(frame.text)
            return

        if isinstance(frame, LLMFullResponseStartFrame):
            self._current_llm_text_parts = []
            return

        if isinstance(frame, LLMTextFrame):
            if frame.id in self._seen_llm_text_ids:
                return
            self._seen_llm_text_ids.add(frame.id)
            self._current_llm_text_parts.append(frame.text)
            return

        if isinstance(frame, LLMFullResponseEndFrame):
            if self._current_turn is not None:
                self._current_turn.bot_text = "".join(self._current_llm_text_parts).strip()
            return

        if isinstance(frame, BotStoppedSpeakingFrame):
            self._finalize_current_turn()
            return

        if isinstance(frame, MetricsFrame):
            if frame.id in self._seen_frame_ids:
                return
            self._seen_frame_ids.add(frame.id)
            for m in frame.data:
                self._apply_metric(m)

    def _start_new_turn(self, user_text: str):
        if self._current_turn is not None:
            self._finalize_current_turn()
        self._turn_counter += 1
        turn = TurnRecord(index=self._turn_counter, user_text=user_text, started_at=time.monotonic())
        turn.vad_inferences = len(self._pending_vad_times_ms)
        turn.vad_time_ms = sum(self._pending_vad_times_ms)
        self._pending_vad_times_ms = []
        self._current_turn = turn
        self._current_llm_text_parts = []

    def _finalize_current_turn(self):
        if self._current_turn is None:
            return
        self._current_turn.ended_at = time.monotonic()
        self._turns.append(self._current_turn)
        self._current_turn = None

    def _apply_metric(self, m: MetricsData):
        stats = self._by_component[m.processor]
        category = self._component_category.get(m.processor)
        turn = self._current_turn

        if isinstance(m, TTFBMetricsData):
            stats.ttfb.append(m.value)
            if turn is not None:
                if category == "STT":
                    turn.stt_ttfb = m.value
                elif category == "LLM":
                    turn.llm_ttfb = m.value
                elif category == "TTS" and turn.tts_ttfb is None:
                    turn.tts_ttfb = m.value  # 1er chunk audio de la réponse
        elif isinstance(m, ProcessingMetricsData):
            stats.processing.append(m.value)
            if turn is not None and category == "STT":
                turn.stt_processing = m.value
        elif isinstance(m, LLMUsageMetricsData):
            stats.llm_calls += 1
            stats.llm_prompt_tokens += m.value.prompt_tokens
            stats.llm_completion_tokens += m.value.completion_tokens
            stats.llm_total_tokens += m.value.total_tokens
            if turn is not None:
                turn.llm_prompt_tokens += m.value.prompt_tokens
                turn.llm_completion_tokens += m.value.completion_tokens
                turn.llm_total_tokens += m.value.total_tokens
        elif isinstance(m, STTUsageMetricsData):
            stats.stt_audio_seconds += m.value.audio_seconds
            if turn is not None:
                turn.stt_audio_seconds += m.value.audio_seconds
        elif isinstance(m, TTSUsageMetricsData):
            stats.tts_characters += m.value
            if turn is not None:
                turn.tts_characters += m.value
        elif isinstance(m, TurnMetricsData):
            stats.turn_predictions += 1
            if m.is_complete:
                stats.turn_complete += 1
        elif isinstance(m, (TTFAMetricsData, TTFATMetricsData)):
            # dérivées de TTFB (déjà comptée séparément) : pas de double compte
            pass

    # ── Export ────────────────────────────────────────────────────────
    def finalize(self) -> Path | None:
        """Écrit summary.txt + metrics.png dans un dossier horodaté sous
        `output_dir`. Renvoie le dossier créé, ou None si rien n'a été
        mesuré (évite de polluer le disque pour un run vide)."""
        if self._current_turn is not None:
            # Tour encore ouvert (ex: Ctrl-C pendant la réponse) : on le garde
            # quand même, avec ce qui a été mesuré jusque-là.
            self._turns.append(self._current_turn)
            self._current_turn = None

        duration = time.monotonic() - self._started_at
        if not self._by_component and not self._vad_inference_times_ms and not self._turns:
            return None

        run_dir = self._output_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir.mkdir(parents=True, exist_ok=True)

        self._write_text_report(run_dir / "summary.txt", duration)
        self._write_chart(run_dir / "metrics.png", duration)
        return run_dir

    def _write_text_report(self, path: Path, duration: float):
        lines = [
            "Rapport de performance — pipeline vocal",
            f"Durée totale de la conversation : {duration:.1f}s",
            "=" * 60,
        ]

        if self._turns:
            lines.append("")
            lines.append("HISTORIQUE — tour par tour")
            lines.append("=" * 60)
            for turn in self._turns:
                lines += self._format_turn(turn)

            lines.append("")
            lines.append("RÉCAPITULATIF PAR COMPOSANT")
            lines.append("=" * 60)

        if self._vad_inference_times_ms:
            vt = self._vad_inference_times_ms
            lines += [
                "",
                "VAD (Silero)",
                f"  Inférences          : {len(vt)}",
                f"  Temps moyen/inf.    : {statistics.mean(vt):.2f} ms",
                f"  Temps min/max       : {min(vt):.2f} / {max(vt):.2f} ms",
                f"  Temps CPU total     : {sum(vt) / 1000:.2f} s",
            ]

        for name, stats in sorted(self._by_component.items()):
            lines.append("")
            lines.append(name)
            if stats.ttfb:
                lines.append(
                    f"  TTFB                : moy {statistics.mean(stats.ttfb):.3f}s "
                    f"(min {min(stats.ttfb):.3f}s / max {max(stats.ttfb):.3f}s) sur {len(stats.ttfb)} appel(s)"
                )
            if stats.processing:
                lines.append(
                    f"  Temps de traitement : moy {statistics.mean(stats.processing):.3f}s "
                    f"(min {min(stats.processing):.3f}s / max {max(stats.processing):.3f}s) sur {len(stats.processing)} appel(s)"
                )
            if stats.llm_calls:
                lines.append(
                    f"  Tokens LLM          : {stats.llm_calls} appel(s), "
                    f"{stats.llm_prompt_tokens} prompt / {stats.llm_completion_tokens} completion / "
                    f"{stats.llm_total_tokens} total"
                )
            if stats.stt_audio_seconds:
                lines.append(f"  Audio transcrit     : {stats.stt_audio_seconds:.1f}s")
            if stats.tts_characters:
                lines.append(f"  Caractères synthétisés : {stats.tts_characters}")
            if stats.turn_predictions:
                lines.append(
                    f"  Détection de tour   : {stats.turn_complete}/{stats.turn_predictions} complet(s)"
                )

        path.write_text("\n".join(lines), encoding="utf-8")

    def _format_turn(self, turn: TurnRecord) -> list[str]:
        lines = [f"Tour {turn.index}"]
        lines.append(f'  Vous : "{turn.user_text}"')
        if turn.bot_text:
            lines.append(f'  Elle : "{turn.bot_text}"')
        else:
            lines.append("  Elle : (pas de réponse — tour interrompu ou en cours)")

        total = turn.total_latency
        lines.append(
            f"  Temps de réponse total : {total:.2f}s" if total is not None else
            "  Temps de réponse total : (tour non terminé)"
        )

        if turn.vad_inferences:
            lines.append(
                f"  VAD  : {turn.vad_inferences} inférence(s), {turn.vad_time_ms:.1f} ms cumulées"
            )
        if turn.stt_ttfb is not None or turn.stt_processing is not None or turn.stt_audio_seconds:
            parts = []
            if turn.stt_ttfb is not None:
                parts.append(f"TTFB {turn.stt_ttfb:.3f}s")
            if turn.stt_processing is not None:
                parts.append(f"traitement {turn.stt_processing:.3f}s")
            if turn.stt_audio_seconds:
                parts.append(f"{turn.stt_audio_seconds:.1f}s audio transcrit")
            lines.append(f"  STT  : {', '.join(parts)}")
        if turn.llm_ttfb is not None or turn.llm_total_tokens:
            parts = []
            if turn.llm_ttfb is not None:
                parts.append(f"TTFB {turn.llm_ttfb:.3f}s")
            if turn.llm_total_tokens:
                parts.append(
                    f"{turn.llm_total_tokens} tokens ({turn.llm_prompt_tokens} prompt / "
                    f"{turn.llm_completion_tokens} completion)"
                )
            lines.append(f"  LLM  : {', '.join(parts)}")
        if turn.tts_ttfb is not None or turn.tts_characters:
            parts = []
            if turn.tts_ttfb is not None:
                parts.append(f"TTFB {turn.tts_ttfb:.3f}s")
            if turn.tts_characters:
                parts.append(f"{turn.tts_characters} caractères synthétisés")
            lines.append(f"  TTS  : {', '.join(parts)}")

        lines.append("")
        return lines

    def _write_chart(self, path: Path, duration: float):
        components = sorted(self._by_component.keys())
        has_vad = bool(self._vad_inference_times_ms)

        fig = plt.figure(figsize=(12, 8))
        gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1])
        ax = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[1, :])

        # ── Latence moyenne par composant (TTFB + traitement/inférence) ──
        labels, ttfb_vals, proc_vals = [], [], []
        for name in components:
            stats = self._by_component[name]
            labels.append(name)
            ttfb_vals.append(statistics.mean(stats.ttfb) if stats.ttfb else 0)
            proc_vals.append(statistics.mean(stats.processing) if stats.processing else 0)
        if has_vad:
            labels.append("VAD (Silero)")
            ttfb_vals.append(0)
            proc_vals.append(statistics.mean(self._vad_inference_times_ms) / 1000)

        if labels:
            x = range(len(labels))
            ax.bar([i - 0.2 for i in x], ttfb_vals, width=0.4, label="TTFB")
            ax.bar([i + 0.2 for i in x], proc_vals, width=0.4, label="Traitement / inférence")
            ax.set_xticks(list(x))
            ax.set_xticklabels(labels, rotation=20, ha="right")
            ax.set_ylabel("secondes")
            ax.legend()
        else:
            ax.axis("off")
        ax.set_title("Latence moyenne par composant")

        # ── Ressources consommées (tokens LLM, audio STT, caractères TTS) ──
        usage_labels, usage_vals = [], []
        for name in components:
            stats = self._by_component[name]
            if stats.llm_total_tokens:
                usage_labels.append(f"{name}\n(tokens LLM)")
                usage_vals.append(stats.llm_total_tokens)
            if stats.stt_audio_seconds:
                usage_labels.append(f"{name}\n(s audio STT)")
                usage_vals.append(stats.stt_audio_seconds)
            if stats.tts_characters:
                usage_labels.append(f"{name}\n(caractères TTS)")
                usage_vals.append(stats.tts_characters)

        if usage_vals:
            ax2.bar(range(len(usage_labels)), usage_vals, color="#4C72B0")
            ax2.set_xticks(range(len(usage_labels)))
            ax2.set_xticklabels(usage_labels, rotation=20, ha="right", fontsize=8)
            ax2.set_title("Ressources consommées")
        else:
            ax2.axis("off")
            ax2.text(0.5, 0.5, "Pas de données d'usage", ha="center", va="center")

        # ── Latence par tour de conversation, dans l'ordre (STT/LLM/TTS) ──
        if self._turns:
            turn_labels = [f"T{t.index}" for t in self._turns]
            stt_v = [t.stt_ttfb or 0 for t in self._turns]
            llm_v = [t.llm_ttfb or 0 for t in self._turns]
            tts_v = [t.tts_ttfb or 0 for t in self._turns]
            x3 = range(len(self._turns))
            ax3.bar(x3, stt_v, label="STT (TTFB)")
            ax3.bar(x3, llm_v, bottom=stt_v, label="LLM (TTFB)")
            bottom2 = [s + l for s, l in zip(stt_v, llm_v)]
            ax3.bar(x3, tts_v, bottom=bottom2, label="TTS (TTFB)")
            ax3.set_xticks(list(x3))
            ax3.set_xticklabels(turn_labels)
            ax3.set_ylabel("secondes")
            ax3.set_title("Latence par tour de conversation (l'un après l'autre)")
            ax3.legend()
        else:
            ax3.axis("off")
            ax3.text(0.5, 0.5, "Pas de tour de conversation enregistré", ha="center", va="center")

        fig.suptitle(f"Conversation — durée totale {duration:.1f}s")
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
