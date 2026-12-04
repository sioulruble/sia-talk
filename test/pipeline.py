#!/usr/bin/env python3
"""
Pipeline vocal minimal : mic → VAD (Silero) → ASR (Whisper) → LLM (Claude) → TTS
Chaque étape = un thread. Les queues sont les tuyaux entre étapes.
"""

import queue
import threading
import numpy as np
import sounddevice as sd
import torch
import whisper
import anthropic
import pyttsx3

# ── Config ────────────────────────────────────────────────────────────────────
RATE          = 16_000        # Hz — requis par Silero VAD
CHUNK         = 512           # frames/callback → 32 ms par chunk
VAD_THRESH    = 0.5           # seuil de détection vocale (0–1)
SILENCE_MS    = 700           # ms de silence pour couper l'énoncé
ASR_MODEL     = "tiny"        # tiny | base | small | medium | large
ASR_LANG      = "fr"          # None = auto-détect
LLM_MODEL     = "claude-haiku-4-5-20251001"
LLM_MAX_TOK   = 300
SYSTEM_PROMPT = "Tu es un assistant vocal concis. Réponds en 1-2 phrases maximum."

# ── Queues (tuyaux entre étapes) ──────────────────────────────────────────────
q_pcm    = queue.Queue()   # chunks PCM bruts (int16)
q_speech = queue.Queue()   # segments de parole (float32, normalisé)
q_text   = queue.Queue()   # texte transcrit
q_reply  = queue.Queue()   # réponse LLM

# ── Chargement des modèles (une seule fois au démarrage) ──────────────────────
print("Chargement VAD …")
vad, _ = torch.hub.load("snakers4/silero-vad", "silero_vad", force_reload=False)
vad.eval()

print("Chargement Whisper …")
asr = whisper.load_model(ASR_MODEL)

print("Init TTS …")
tts = pyttsx3.init()

llm = anthropic.Anthropic()
print("Prêt !\n")


# ── Étape 1 : Microphone ──────────────────────────────────────────────────────
def mic_stage():
    def callback(indata, frames, time, status):
        q_pcm.put(indata[:, 0].copy())   # extrait canal mono (int16)

    with sd.InputStream(samplerate=RATE, channels=1, dtype="int16",
                        blocksize=CHUNK, callback=callback):
        print("🎤 En écoute … (Ctrl-C pour quitter)")
        threading.Event().wait()   # bloque le thread indéfiniment


# ── Étape 2 : VAD — Silero ────────────────────────────────────────────────────
def vad_stage():
    SILENCE_LIMIT = max(1, int(SILENCE_MS / (1000 * CHUNK / RATE)))
    buf, silent, speaking = [], 0, False

    while True:
        chunk  = q_pcm.get()
        tensor = torch.from_numpy(chunk.astype(np.float32) / 32768.0)

        with torch.no_grad():
            prob = vad(tensor, RATE).item()

        if prob > VAD_THRESH:
            speaking, silent = True, 0
            buf.append(chunk)
        elif speaking:
            buf.append(chunk)
            silent += 1
            if silent >= SILENCE_LIMIT:
                speech = np.concatenate(buf).astype(np.float32) / 32768.0
                q_speech.put(speech)
                buf, silent, speaking = [], 0, False


# ── Étape 3 : ASR — Whisper ───────────────────────────────────────────────────
def asr_stage():
    while True:
        audio  = q_speech.get()
        result = asr.transcribe(audio, language=ASR_LANG, fp16=False)
        text   = result["text"].strip()
        if text:
            print(f"[VOUS] {text}")
            q_text.put(text)


# ── Étape 4 : LLM — Claude streaming ─────────────────────────────────────────
def llm_stage():
    history = []
    while True:
        user_msg = q_text.get()
        history.append({"role": "user", "content": user_msg})

        reply = ""
        with llm.messages.stream(
            model=LLM_MODEL,
            max_tokens=LLM_MAX_TOK,
            system=SYSTEM_PROMPT,
            messages=history,
        ) as stream:
            for token in stream.text_stream:
                reply += token

        print(f"[AI]   {reply}")
        history.append({"role": "assistant", "content": reply})
        q_reply.put(reply)


# ── Étape 5 : TTS — pyttsx3 ──────────────────────────────────────────────────
def tts_stage():
    while True:
        text = q_reply.get()
        tts.say(text)
        tts.runAndWait()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    stages  = [mic_stage, vad_stage, asr_stage, llm_stage, tts_stage]
    threads = [threading.Thread(target=fn, daemon=True) for fn in stages]
    for t in threads:
        t.start()
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        print("\nAu revoir.")
