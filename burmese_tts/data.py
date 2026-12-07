"""Manifest reading, feature extraction and batching.

Manifest format (UTF-8 CSV with a header), one utterance per row::

    audio,text,style
    wavs/0001.wav,မင်္ဂလာပါ။,neutral
    wavs/0002.wav,ဒီနေ့ ရာသီဥတု အရမ်းကောင်းတယ်။,happy

``audio`` is resolved relative to the manifest's folder. Audio is resampled to
the configured sample rate and converted to mono.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import torch

from .audio import AudioConfig, wav_to_logmel
from .text import Frontend, Vocab

log = logging.getLogger(__name__)


@dataclass
class Utterance:
    audio: Path
    text: str
    style: str


def read_manifest(path: str | Path) -> list[Utterance]:
    path = Path(path)
    rows: list[Utterance] = []
    with path.open(encoding="utf-8", newline="") as fh:
        for rec in csv.DictReader(fh):
            text = (rec.get("text") or "").strip()
            audio = (rec.get("audio") or "").strip()
            if not text or not audio:
                continue
            rows.append(
                Utterance(
                    audio=(path.parent / audio).resolve(),
                    text=text,
                    style=(rec.get("style") or "neutral").strip() or "neutral",
                )
            )
    if not rows:
        raise ValueError(f"no usable rows in manifest {path}")
    return rows


def style_inventory(utts: list[Utterance]) -> list[str]:
    """Style names in a stable order, 'neutral' first when present."""
    names = sorted({u.style for u in utts})
    if "neutral" in names:
        names.remove("neutral")
        names.insert(0, "neutral")
    return names


def build_items(
    utts: list[Utterance],
    frontend: Frontend,
    vocab: Vocab,
    styles: list[str],
    audio_cfg: AudioConfig,
) -> list[dict]:
    """Turn utterances into tensors-ready dicts. Drops clips with fewer frames than phonemes."""
    items: list[dict] = []
    for u in utts:
        ids = vocab.encode(frontend.to_ipa(u.text))
        if not ids:
            log.warning("skipping %s: no phonemes", u.audio)
            continue
        wav, _ = librosa.load(str(u.audio), sr=audio_cfg.sr, mono=True)
        mel = wav_to_logmel(wav, audio_cfg)
        if mel.shape[0] < len(ids):
            log.warning("skipping %s: %d frames < %d phonemes", u.audio, mel.shape[0], len(ids))
            continue
        items.append({"phones": ids, "mel": mel, "style": styles.index(u.style)})
    if not items:
        raise ValueError("no trainable utterances after feature extraction")
    return items


def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
    b = len(batch)
    n_max = max(len(x["phones"]) for x in batch)
    t_max = max(x["mel"].shape[0] for x in batch)
    n_mels = batch[0]["mel"].shape[1]

    phones = torch.zeros(b, n_max, dtype=torch.long)
    phone_valid = torch.zeros(b, n_max, dtype=torch.bool)
    mel = torch.zeros(b, t_max, n_mels)
    mel_valid = torch.zeros(b, t_max, dtype=torch.bool)
    styles = torch.zeros(b, dtype=torch.long)
    for i, x in enumerate(batch):
        n = len(x["phones"])
        t = x["mel"].shape[0]
        phones[i, :n] = torch.tensor(x["phones"], dtype=torch.long)
        phone_valid[i, :n] = True
        mel[i, :t] = torch.from_numpy(np.asarray(x["mel"], dtype=np.float32))
        mel_valid[i, :t] = True
        styles[i] = x["style"]
    return {"phones": phones, "phone_valid": phone_valid, "mel": mel, "mel_valid": mel_valid, "styles": styles}
