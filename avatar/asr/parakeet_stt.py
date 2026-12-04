"""Service STT Pipecat pour Parakeet MLX (équivalent de WhisperSTTServiceMLX)."""

from collections.abc import AsyncGenerator

import numpy as np
from loguru import logger

from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.utils.time import time_now_iso8601

from .parakeet_asr import PARAKEET_MODEL, preload, transcribe_async


class ParakeetSTTServiceMLX(SegmentedSTTService):
    """Transcrit chaque énoncé (segmenté par la VAD) avec Parakeet MLX."""

    @property
    def wants_wav_segments(self) -> bool:
        # PCM 16 bits brut, comme Whisper MLX
        return False

    def __init__(self, *, model: str = PARAKEET_MODEL, **kwargs):
        super().__init__(sample_rate=16_000, settings=STTSettings(model=model, language=None), **kwargs)
        self._model_id = model
        preload(model)

    def can_generate_metrics(self) -> bool:
        return True

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        try:
            await self.start_processing_metrics()
            audio_float = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
            text = await transcribe_async(audio_float, self._model_id)
            await self.stop_processing_metrics()
            if text:
                logger.debug(f"Transcription: [{text}]")
                yield TranscriptionFrame(text, self._user_id, time_now_iso8601())
        except Exception as e:
            yield ErrorFrame(error=f"Parakeet error: {e}")
