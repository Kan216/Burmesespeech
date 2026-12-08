"""Train the Burmese TTS model from a manifest.

    python -m burmese_tts.train --manifest data/manifest.csv --out runs/my_run

Writes ``<out>/model.pt`` (weights) and ``<out>/config.json`` (model + audio
config, style names, phoneme vocabulary) that :mod:`burmese_tts.synthesize`
loads.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import torch

from .audio import AudioConfig
from .data import build_items, collate, read_manifest, style_inventory
from .model import BurmeseTTS, ModelConfig, count_parameters
from .text import Frontend, Vocab

log = logging.getLogger("burmese_tts.train")


@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 8
    lr: float = 5e-4
    warmup_steps: int = 400
    grad_clip: float = 1.0
    seed: int = 1234
    log_every: int = 10
    align_prior: float = 1.0  # weight of the diagonal alignment prior (0 disables)
    save_every: int = 0  # epochs between checkpoint saves; 0 = only at the end


def _batches(items: list[dict], batch_size: int, rng: random.Random) -> list[list[dict]]:
    order = list(range(len(items)))
    rng.shuffle(order)
    return [[items[i] for i in order[s : s + batch_size]] for s in range(0, len(order), batch_size)]


def _save(out_dir, model, model_cfg, audio_cfg, styles, vocab, frontend, epoch, step, last) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    meta = {
        "model": model_cfg.to_dict(),
        "audio": audio_cfg.to_dict(),
        "styles": styles,
        "vocab": vocab.to_json(),
        "voice": frontend.g2p.voice,
        "epochs": epoch,
        "steps": step,
        "final_losses": last,
    }
    (out_dir / "config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("saved checkpoint to %s (epoch %d)", out_dir, epoch)
    return meta


def train(
    manifest: str | Path,
    out_dir: str | Path,
    model_cfg: ModelConfig | None = None,
    audio_cfg: AudioConfig | None = None,
    train_cfg: TrainConfig | None = None,
    device: str = "cpu",
    resume: str | Path | None = None,
) -> dict:
    train_cfg = train_cfg or TrainConfig()
    audio_cfg = audio_cfg or AudioConfig()
    random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)

    utts = read_manifest(manifest)
    frontend = Frontend()
    vocab = Vocab.from_ipa_strings([frontend.to_ipa(u.text) for u in utts])
    start_epoch = 1
    if resume:
        meta_old = json.loads((Path(resume) / "config.json").read_text(encoding="utf-8"))
        if meta_old["vocab"] != vocab.to_json():
            raise ValueError("cannot resume: the manifest's phoneme set differs from the checkpoint's")
        start_epoch = int(meta_old["epochs"]) + 1
    styles = style_inventory(utts)
    items = build_items(utts, frontend, vocab, styles, audio_cfg)
    log.info("utterances=%d styles=%s vocab=%d", len(items), styles, len(vocab))

    model_cfg = model_cfg or ModelConfig()
    model_cfg.n_vocab = len(vocab)
    model_cfg.n_mels = audio_cfg.n_mels
    model_cfg.n_styles = len(styles)
    model = BurmeseTTS(model_cfg).to(device)
    if resume:
        model.load_state_dict(torch.load(Path(resume) / "model.pt", map_location=device))
        log.info("resumed from %s at epoch %d", resume, start_epoch)
    model.align_prior_weight = train_cfg.align_prior
    log.info("parameters: %.2fM", count_parameters(model) / 1e6)

    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, betas=(0.9, 0.99), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(train_cfg.warmup_steps, 1)))
    rng = random.Random(train_cfg.seed)
    step = 0
    last: dict[str, float] = {}
    model.train()
    for epoch in range(start_epoch, train_cfg.epochs + 1):
        epoch_loss = 0.0
        n_batches = 0
        for batch in _batches(items, train_cfg.batch_size, rng):
            x = {k: v.to(device) for k, v in collate(batch).items()}
            out = model.forward_train(x["phones"], x["phone_valid"], x["styles"], x["mel"], x["mel_valid"])
            loss = out["mel"] + out["dur"] + out["nll"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            opt.step()
            sched.step()
            step += 1
            n_batches += 1
            epoch_loss += loss.item()
            last = {k: out[k].item() for k in ("mel", "dur", "nll")}
            if step % train_cfg.log_every == 0:
                log.info("epoch %d step %d loss %.4f %s", epoch, step, loss.item(), last)
        log.info("epoch %d mean loss %.4f", epoch, epoch_loss / max(n_batches, 1))
        if train_cfg.save_every and epoch % train_cfg.save_every == 0 and epoch < train_cfg.epochs:
            _save(out_dir, model, model_cfg, audio_cfg, styles, vocab, frontend, epoch, step, last)

    meta = _save(out_dir, model, model_cfg, audio_cfg, styles, vocab, frontend, epoch, step, last)
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--enc-layers", type=int, default=4)
    p.add_argument("--dec-layers", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--align-prior", type=float, default=1.0, help="diagonal alignment prior weight (0 = off)")
    p.add_argument("--resume", help="checkpoint folder to continue from (optimizer restarts with warmup)")
    p.add_argument("--save-every", type=int, default=10, help="save a checkpoint every N epochs (0 = only at the end)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    model_cfg = ModelConfig(
        n_vocab=0, d_model=args.d_model, enc_layers=args.enc_layers, dec_layers=args.dec_layers
    )
    train(
        args.manifest,
        args.out,
        model_cfg=model_cfg,
        train_cfg=TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, save_every=args.save_every, align_prior=args.align_prior),
        device=args.device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
