"""Audio features: log-mel extraction and a Griffin-Lim vocoder.

Griffin-Lim needs no pretrained weights, so the whole pipeline runs end to end
on CPU. Its output is intelligible but buzzy; a neural vocoder (HiFi-GAN or
Vocos class) is the planned upgrade and can replace :func:`logmel_to_wav`
without touching the acoustic model.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np


@dataclass
class AudioConfig:
    sr: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 80
    fmin: float = 0.0
    fmax: float = 8000.0
    griffin_lim_iters: int = 60
    log_floor: float = 1e-5

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def wav_to_logmel(y: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    """Waveform [samples] -> log-mel [frames, n_mels]."""
    mel = librosa.feature.melspectrogram(
        y=y.astype(np.float32),
        sr=cfg.sr,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        power=2.0,
    )
    return np.log(np.maximum(mel, cfg.log_floor)).T.astype(np.float32)


def logmel_to_wav(logmel: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    """Log-mel [frames, n_mels] -> waveform [samples] via Griffin-Lim, peak-normalised."""
    power_mel = np.exp(logmel.T).astype(np.float32)
    wav = librosa.feature.inverse.mel_to_audio(
        power_mel,
        sr=cfg.sr,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        power=2.0,
        n_iter=cfg.griffin_lim_iters,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
    )
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0.95:  # only scale down; never amplify quiet output
        wav = wav * (0.95 / peak)
    return wav.astype(np.float32)
