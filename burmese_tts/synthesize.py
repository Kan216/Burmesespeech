"""Burmese text -> speech with selectable voice styles.

    python -m burmese_tts.synthesize --ckpt runs/my_run --text "မင်္ဂလာပါ။" --style happy --out hello.wav
    python -m burmese_tts.synthesize --ckpt runs/my_run --list-styles
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .audio import AudioConfig, logmel_to_wav
from .model import BurmeseTTS, ModelConfig
from .text import Frontend, Vocab


class Synthesizer:
    def __init__(self, ckpt_dir: str | Path, device: str = "cpu") -> None:
        ckpt_dir = Path(ckpt_dir)
        meta = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        self.styles: list[str] = meta["styles"]
        self.audio = AudioConfig(**meta["audio"])
        self.vocab = Vocab.from_json(meta["vocab"])
        self.model = BurmeseTTS(ModelConfig(**meta["model"]))
        state = torch.load(ckpt_dir / "model.pt", map_location=device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.device = device
        self.frontend = Frontend(meta.get("voice", "my"))

    def list_styles(self) -> list[str]:
        return list(self.styles)

    def synthesize(self, text: str, style: str | None = None, speed: float = 1.0) -> tuple[np.ndarray, int]:
        """Return (waveform float32 in [-1, 1], sample_rate)."""
        if speed <= 0:
            raise ValueError("speed must be > 0")
        style = style or self.styles[0]
        if style not in self.styles:
            raise ValueError(f"unknown style '{style}'. available: {', '.join(self.styles)}")
        ipa = self.frontend.to_ipa(text)
        if not ipa.strip():
            raise ValueError("no speakable Burmese text in input")
        phones = torch.tensor([self.vocab.encode(ipa)], dtype=torch.long, device=self.device)
        style_id = torch.tensor([self.styles.index(style)], dtype=torch.long, device=self.device)
        logmel = self.model.infer(phones, style_id, speed=speed)[0].cpu().numpy()
        return logmel_to_wav(logmel, self.audio), self.audio.sr


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Burmese TTS synthesis")
    p.add_argument("--ckpt", required=True, help="checkpoint folder with model.pt and config.json")
    p.add_argument("--text", help="Burmese text to speak")
    p.add_argument("--style", default=None, help="voice style name (default: first style in checkpoint)")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--out", default="output.wav")
    p.add_argument("--list-styles", action="store_true")
    args = p.parse_args(argv)

    tts = Synthesizer(args.ckpt)
    if args.list_styles:
        print("\n".join(tts.list_styles()))
        return
    if not args.text:
        p.error("--text is required unless --list-styles is given")
    wav, sr = tts.synthesize(args.text, style=args.style, speed=args.speed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), wav, sr, subtype="PCM_16")
    print(f"wrote {out} ({len(wav) / sr:.2f}s, {sr} Hz, style={args.style or tts.styles[0]})")


if __name__ == "__main__":
    main()
