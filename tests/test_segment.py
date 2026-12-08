import numpy as np

from burmese_tts.segment import Pause, choose_boundaries, find_pauses, split_sentences


def test_split_sentences_keeps_punctuation():
    s = split_sentences("ပထမ စာကြောင်း။ ဒုတိယ၊ စာကြောင်း။\nတတိယ။")
    assert s == ["ပထမ စာကြောင်း။", "ဒုတိယ၊ စာကြောင်း။", "တတိယ။"]


def test_choose_boundaries_prefers_proportional_pauses():
    # three sentences of weights 10, 20, 10 over 0..4 s; the right cuts are near 1 s and 3 s
    pauses = [Pause(0.45, 0.55), Pause(0.95, 1.05), Pause(2.0, 2.1), Pause(2.95, 3.05)]
    cuts = choose_boundaries([10, 20, 10], pauses, 0.0, 4.0)
    assert [round(p.mid, 1) for p in cuts] == [1.0, 3.0]


def test_find_pauses_detects_gap():
    sr = 16000
    t = np.arange(sr) / sr
    tone = 0.5 * np.sin(2 * np.pi * 220 * t)
    wav = np.concatenate([tone, np.zeros(sr // 2), tone]).astype(np.float32)
    pauses = find_pauses(wav, sr)
    assert any(0.9 < p.start < 1.1 and 1.4 < p.end < 1.6 for p in pauses)
