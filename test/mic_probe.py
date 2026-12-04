#!/usr/bin/env python3
"""Diagnostic rapide : vérifie que le micro par défaut délivre bien du signal.

Lance 5 secondes de capture au même sample rate que le pipeline (16kHz mono)
et affiche le niveau RMS de chaque bloc de 200ms. Parlez pendant que ça tourne.

Usage: python3 mic_probe.py
"""

import time

import numpy as np
import pyaudio

RATE = 16000
CHUNK = int(RATE * 0.2)  # 200ms

pa = pyaudio.PyAudio()

print("Périphériques d'entrée disponibles :")
for i in range(pa.get_device_count()):
    info = pa.get_device_info_by_index(i)
    if info["maxInputChannels"] > 0:
        print(f"  [{i}] {info['name']} (maxInputChannels={info['maxInputChannels']})")

default_in = pa.get_default_input_device_info()
print(f"\nPériphérique d'entrée par défaut : [{default_in['index']}] {default_in['name']}")

stream = pa.open(
    format=pa.get_format_from_width(2),
    channels=1,
    rate=RATE,
    frames_per_buffer=CHUNK,
    input=True,
)

print("\nCapture 5s — PARLEZ MAINTENANT...\n")
t0 = time.monotonic()
while time.monotonic() - t0 < 5.0:
    data = stream.read(CHUNK, exception_on_overflow=False)
    audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(audio**2)))
    bar = "#" * int(rms * 200)
    print(f"[{time.monotonic()-t0:4.1f}s] RMS={rms:.4f} {bar}")

stream.stop_stream()
stream.close()
pa.terminate()

print("\nSi tous les RMS affichés sont ~0.0000 (barre vide) alors que vous avez")
print("parlé : le micro ne délivre aucun signal à Python — vérifiez Réglages")
print("Système > Confidentialité et sécurité > Microphone, et donnez l'accès")
print("à votre terminal (Terminal/iTerm/VS Code...).")
