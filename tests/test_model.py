import torch

from burmese_tts.model import BurmeseTTS, ModelConfig, gaussian_logp


def _small_model() -> BurmeseTTS:
    torch.manual_seed(0)
    cfg = ModelConfig(n_vocab=20, n_mels=16, n_styles=3, d_model=32, n_heads=2,
                      enc_layers=1, dec_layers=1, dropout=0.0, max_len=512)
    return BurmeseTTS(cfg)


def test_gaussian_logp_matches_closed_form():
    x = torch.randn(1, 5, 4)
    mu = torch.randn(1, 3, 4)
    logs = torch.randn(1, 3, 4) * 0.1
    got = gaussian_logp(x, mu, logs)
    d = torch.distributions.Normal(mu.unsqueeze(1), torch.exp(logs).unsqueeze(1))
    want = d.log_prob(x.unsqueeze(2)).sum(-1)
    assert torch.allclose(got, want, atol=1e-4)


def test_training_forward_backward_is_finite():
    model = _small_model()
    phones = torch.randint(1, 20, (2, 6))
    phone_valid = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    mel = torch.randn(2, 14, 16)
    mel_valid = torch.tensor([[1] * 14, [1] * 9 + [0] * 5], dtype=torch.bool)
    styles = torch.tensor([0, 2])
    out = model.forward_train(phones, phone_valid, styles, mel, mel_valid)
    loss = out["mel"] + out["dur"] + out["nll"]
    assert torch.isfinite(loss)
    loss.backward()
    assert out["durations"][0].sum().item() == 14
    assert out["durations"][1].sum().item() == 9


def test_inference_length_follows_speed_and_style_changes_output():
    import math

    model = _small_model().eval()
    # Pin the duration predictor to ~4 frames per phoneme so the speed control is observable.
    with torch.no_grad():
        model.dur_pred.proj.weight.zero_()
        model.dur_pred.proj.bias.fill_(math.log(5.0))
    phones = torch.randint(1, 20, (1, 8))
    slow = model.infer(phones, torch.tensor([0]), speed=0.5)
    normal = model.infer(phones, torch.tensor([0]), speed=1.0)
    fast = model.infer(phones, torch.tensor([0]), speed=2.0)
    # 8 phonemes x 4 frames at speed 1.0; speed scales the duration directly.
    assert slow.shape[1] == 64 and normal.shape[1] == 32 and fast.shape[1] == 16
    a = model.infer(phones, torch.tensor([0]))
    b = model.infer(phones, torch.tensor([1]))
    assert not torch.allclose(a, b)
