"""Lightweight non-autoregressive Burmese TTS (FastSpeech/Glow-TTS style).

    phonemes --> Transformer encoder (+ style embedding) --> h [N, d]
    h --> alignment prior (mu, log sigma per phoneme) -- used only for MAS
    h --> duration predictor --> frames per phoneme
    h expanded to frames --> Transformer decoder (+ style) --> log-mel [T, n_mels]

Training uses MAS durations (no external aligner). Inference uses predicted
durations, so one forward pass per utterance. Voice styles are learned
embeddings selected by index at inference.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .mas import beta_binomial_prior, maximum_path

LOG_2PI = math.log(2.0 * math.pi)


@dataclass
class ModelConfig:
    n_vocab: int
    n_mels: int = 80
    n_styles: int = 1
    d_model: int = 192
    n_heads: int = 2
    enc_layers: int = 4
    dec_layers: int = 4
    ff_mult: int = 4
    dropout: float = 0.1
    max_len: int = 4096

    def to_dict(self) -> dict:
        return asdict(self)


class SinusoidalPositions(nn.Module):
    def __init__(self, d_model: int, max_len: int) -> None:
        super().__init__()
        pos = torch.arange(max_len).float()[:, None]
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)].unsqueeze(0)


class TransformerStack(nn.Module):
    def __init__(self, cfg: ModelConfig, n_layers: int) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.ff_mult * cfg.d_model,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,  # pre-LN: post-LN collapsed to a constant output in training
        )
        self.pos = SinusoidalPositions(cfg.d_model, cfg.max_len)
        self.layers = nn.TransformerEncoder(
            layer, num_layers=n_layers, norm=nn.LayerNorm(cfg.d_model), enable_nested_tensor=False
        )

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        key_padding = None if valid is None else ~valid
        return self.layers(self.pos(x), src_key_padding_mask=key_padding)


class DurationPredictor(nn.Module):
    """Predicts log(duration + 1) per phoneme with two conv blocks."""

    def __init__(self, d_model: int, kernel: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, 1)

    def forward(self, h: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        mask = None if valid is None else valid.unsqueeze(-1).float()
        y = h.transpose(1, 2)
        y = self.conv1(y if mask is None else y * mask.transpose(1, 2))
        y = self.drop(self.norm1(F.relu(y).transpose(1, 2))).transpose(1, 2)
        y = self.conv2(y if mask is None else y * mask.transpose(1, 2))
        y = self.drop(self.norm2(F.relu(y).transpose(1, 2)))
        return self.proj(y).squeeze(-1)


def gaussian_logp(x: torch.Tensor, mu: torch.Tensor, logs: torch.Tensor) -> torch.Tensor:
    """Log N(x_t; mu_n, sigma_n) summed over mel dims. x [B,T,M], mu/logs [B,N,M] -> [B,T,N]."""
    inv_var = torch.exp(-2.0 * logs)  # [B,N,M]
    # expand the quadratic: (x - mu)^2 * inv_var
    term_x2 = torch.einsum("btm,bnm->btn", x * x, inv_var)
    term_x = torch.einsum("btm,bnm->btn", x, mu * inv_var)
    term_mu = torch.sum(mu * mu * inv_var, dim=-1).unsqueeze(1)
    quad = term_x2 - 2.0 * term_x + term_mu
    const = torch.sum(logs, dim=-1).unsqueeze(1) + 0.5 * x.size(-1) * LOG_2PI
    return -0.5 * quad - const


class BurmeseTTS(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.phone_emb = nn.Embedding(cfg.n_vocab, d, padding_idx=0)
        self.style_emb = nn.Embedding(cfg.n_styles, d)
        self.encoder = TransformerStack(cfg, cfg.enc_layers)
        self.prior = nn.Linear(d, 2 * cfg.n_mels)
        self.dur_pred = DurationPredictor(d, dropout=cfg.dropout)
        self.decoder = TransformerStack(cfg, cfg.dec_layers)
        self.mel_out = nn.Linear(d, cfg.n_mels)
        # weight of the diagonal prior in alignment search; set per step by the trainer
        self.align_prior_weight = 0.0

    def encode(self, phones: torch.Tensor, valid: torch.Tensor | None, styles: torch.Tensor) -> torch.Tensor:
        x = self.phone_emb(phones) + self.style_emb(styles).unsqueeze(1)
        return self.encoder(x, valid)

    def decode(self, frames: torch.Tensor, valid: torch.Tensor | None, styles: torch.Tensor) -> torch.Tensor:
        x = frames + self.style_emb(styles).unsqueeze(1)
        return self.mel_out(self.decoder(x, valid))

    def forward_train(
        self,
        phones: torch.Tensor,  # [B,N] long
        phone_valid: torch.Tensor,  # [B,N] bool
        styles: torch.Tensor,  # [B] long
        mel: torch.Tensor,  # [B,T,M]
        mel_valid: torch.Tensor,  # [B,T] bool
    ) -> dict[str, torch.Tensor]:
        h = self.encode(phones, phone_valid, styles)
        mu, logs = self.prior(h).chunk(2, dim=-1)
        logs = logs.clamp(-6.0, 3.0)

        lp = gaussian_logp(mel, mu, logs)  # [B,T,N], differentiable
        batch, t_max, n_max = lp.shape

        # Alignment is non-differentiable: solve MAS per utterance on the valid block.
        lp_np = lp.detach().cpu().numpy()
        t_lens = mel_valid.sum(1).tolist()
        n_lens = phone_valid.sum(1).tolist()
        align = torch.zeros(batch, t_max, n_max)
        for b in range(batch):
            tb, nb = int(t_lens[b]), int(n_lens[b])
            scores = lp_np[b, :tb, :nb]
            if self.align_prior_weight > 0:
                scores = scores + self.align_prior_weight * beta_binomial_prior(tb, nb)
            align[b, :tb, :nb] = torch.from_numpy(maximum_path(scores))
        align = align.to(lp.device)

        durations = align.sum(dim=1)  # [B,N]
        nll = -(lp * align).sum() / (mel_valid.sum() * mel.size(-1)).clamp(min=1)

        log_dur_target = torch.log(durations + 1.0)
        pred_log_dur = self.dur_pred(h.detach(), phone_valid)  # as in Glow-TTS
        dur_err = (pred_log_dur - log_dur_target) ** 2 * phone_valid.float()
        dur_loss = dur_err.sum() / phone_valid.sum().clamp(min=1)

        expanded = torch.bmm(align, h)  # [B,T,d]: each frame takes its phoneme's state
        mel_pred = self.decode(expanded, mel_valid, styles)
        frame_mask = mel_valid.unsqueeze(-1).float()
        mel_loss = ((mel_pred - mel).abs() * frame_mask).sum() / (mel_valid.sum() * mel.size(-1)).clamp(min=1)

        return {"mel": mel_loss, "dur": dur_loss, "nll": nll, "mel_pred": mel_pred, "durations": durations}

    @torch.no_grad()
    def infer(self, phones: torch.Tensor, styles: torch.Tensor, speed: float = 1.0) -> torch.Tensor:
        """phones [1,N] -> log-mel [1,T,M]. speed > 1 shortens the utterance."""
        if phones.size(0) != 1:
            raise ValueError("infer() takes one utterance at a time")
        h = self.encode(phones, None, styles)
        log_dur = self.dur_pred(h, None)
        dur = torch.round((torch.exp(log_dur) - 1.0) / float(speed)).clamp(min=1).long()[0]
        index = torch.repeat_interleave(torch.arange(h.size(1)), dur)
        expanded = h[:, index]
        return self.decode(expanded, None, styles)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["ModelConfig", "BurmeseTTS", "count_parameters", "gaussian_logp"]
