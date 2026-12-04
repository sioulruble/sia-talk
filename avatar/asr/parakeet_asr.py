import asyncio
import io
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import soundfile as sf
from .base import BaseASR, ASRResult

# NVIDIA Parakeet TDT 0.6B v3 (MLX) — 25 langues européennes, détection auto
PARAKEET_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"

# MLX lie ses streams au thread qui a chargé le modèle : chargement et
# transcriptions passent tous par ce thread unique
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parakeet")


def preload(model_id: str = PARAKEET_MODEL):
    _executor.submit(load_parakeet, model_id).result()


async def transcribe_async(audio: np.ndarray, model_id: str = PARAKEET_MODEL) -> str:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_executor, lambda: transcribe_float(load_parakeet(model_id), audio))


@lru_cache(maxsize=None)
def load_parakeet(model_id: str = PARAKEET_MODEL):
    """Chargé une seule fois par process (partagé entre les sessions)."""
    from parakeet_mlx import from_pretrained
    return from_pretrained(model_id)


def transcribe_float(model, audio: np.ndarray) -> str:
    """audio : float32 mono, au sample rate du modèle (16 kHz)."""
    import mlx.core as mx
    from parakeet_mlx.audio import get_logmel

    cfg = model.preprocessor_config
    if len(audio) < cfg.hop_length:
        return ""
    # float32 comme parakeet_mlx.load_audio (en bfloat16, get_logmel plante)
    mel = get_logmel(mx.array(audio.astype(np.float32)), cfg)
    return model.generate(mel)[0].text.strip()


class ParakeetASR(BaseASR):

    def __init__(self, model_id: str = PARAKEET_MODEL):
        self._model_id = model_id
        preload(model_id)

    async def transcribe(self, audio_bytes: bytes) -> ASRResult:
        audio, rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        audio  = audio.mean(axis=1)
        target = 16_000
        if rate != target:
            n     = int(len(audio) * target / rate)
            audio = np.interp(np.linspace(0, len(audio), n, endpoint=False), np.arange(len(audio)), audio).astype(np.float32)
        text = await transcribe_async(audio, self._model_id)
        print(f"[ASR] detected: {repr(text)}")
        # Parakeet ne renvoie pas la langue détectée
        return ASRResult(text=text, language="")
