"""Shared fixtures. Synthetic clips are sine tones: they exercise the code paths
but say nothing about Burmese speech quality."""

import csv
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

SR = 22050

SEED_SENTENCES = [
    ("မင်္ဂလာပါ။ ကျွန်တော့်နာမည် နာရာ ပါ။", "neutral"),
    ("ဒီနေ့ ရာသီဥတု အရမ်းကောင်းတယ်။", "happy"),
    ("ကျေးဇူးတင်ပါတယ်", "neutral"),
    ("စိတ်ညစ်စရာ သတင်းတစ်ခု ကြားခဲ့ရတယ်။", "sad"),
]


def _tone(seconds: float, base_hz: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    freq = base_hz * (1.0 + 0.1 * np.sin(2 * np.pi * 2.0 * t))
    wav = 0.3 * np.sin(2 * np.pi * np.cumsum(freq) / SR)
    return (wav + 0.01 * rng.standard_normal(wav.shape)).astype(np.float32)


@pytest.fixture
def synthetic_manifest(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    rows = []
    for i, (text, style) in enumerate(SEED_SENTENCES):
        seconds = 1.2 + 0.4 * len(text) / 40
        name = f"utt_{i:03d}.wav"
        sf.write(str(wav_dir / name), _tone(seconds, 150.0 + 40 * i, rng), SR)
        rows.append({"audio": f"wavs/{name}", "text": text, "style": style})
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["audio", "text", "style"])
        w.writeheader()
        w.writerows(rows)
    return manifest
