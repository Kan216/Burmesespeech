"""End-to-end: manifest -> training -> checkpoint -> synthesized WAV."""

import numpy as np
import soundfile as sf

from burmese_tts.model import ModelConfig
from burmese_tts.synthesize import Synthesizer
from burmese_tts.train import TrainConfig, train


def test_train_then_synthesize_with_styles(synthetic_manifest, tmp_path):
    out = tmp_path / "run"
    meta = train(
        synthetic_manifest,
        out,
        model_cfg=ModelConfig(n_vocab=0, d_model=48, n_heads=2, enc_layers=1, dec_layers=1, dropout=0.0),
        train_cfg=TrainConfig(epochs=3, batch_size=2, lr=2e-3, log_every=1000),
    )
    assert (out / "model.pt").exists() and (out / "config.json").exists()
    assert meta["styles"] == ["neutral", "happy", "sad"]
    assert meta["steps"] > 0 and np.isfinite(list(meta["final_losses"].values())).all()

    tts = Synthesizer(out)
    assert tts.list_styles() == ["neutral", "happy", "sad"]
    wav, sr = tts.synthesize("ဒီနေ့ ရာသီဥတု အရမ်းကောင်းတယ်။", style="happy", speed=1.0)
    assert sr == 22050
    assert wav.size > sr * 0.5
    assert np.isfinite(wav).all() and np.max(np.abs(wav)) <= 0.96

    path = tmp_path / "hello.wav"
    sf.write(str(path), wav, sr, subtype="PCM_16")
    info = sf.info(str(path))
    assert info.samplerate == 22050 and info.channels == 1


def test_unknown_style_is_rejected(synthetic_manifest, tmp_path):
    import pytest

    out = tmp_path / "run"
    train(
        synthetic_manifest,
        out,
        model_cfg=ModelConfig(n_vocab=0, d_model=32, n_heads=2, enc_layers=1, dec_layers=1, dropout=0.0),
        train_cfg=TrainConfig(epochs=1, batch_size=4, log_every=1000),
    )
    with pytest.raises(ValueError, match="unknown style"):
        Synthesizer(out).synthesize("ကျေးဇူးတင်ပါတယ်", style="angry")
