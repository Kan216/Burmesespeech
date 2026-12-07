# Burmese TTS (lightweight)

Text in Burmese script goes in, a WAV comes out, with selectable voice styles.
The model is a small non-autoregressive network (~3.8M parameters by default)
trained from scratch on a Burmese manifest, using espeak-ng for phonemes.

**Status: pipeline complete, no trained Burmese voice yet.** The code, tests and
checkpoint format work end to end. Real speech quality needs a labelled Burmese
dataset, which is not in this repo. See [docs/RESEARCH.md](docs/RESEARCH.md) for
the options, the measurements and the next steps.

## How it works

```
text ──► normalise ──► split at punctuation ──► espeak-ng "my" (IPA) ──► char ids
     ──► encoder (+ style embedding) ──► duration predictor
     ──► expand by durations ──► decoder (+ style) ──► log-mel ──► Griffin-Lim ──► WAV
```

| Module | Role |
| --- | --- |
| `burmese_tts/text.py` | Normalisation, espeak-ng G2P (ctypes, no system install), vocabulary |
| `burmese_tts/mas.py` | Monotonic alignment search (Glow-TTS) for durations during training |
| `burmese_tts/model.py` | Acoustic model: encoder, prior, duration predictor, decoder |
| `burmese_tts/audio.py` | Log-mel features and Griffin-Lim vocoder |
| `burmese_tts/data.py` | Manifest reading, feature extraction, batching |
| `burmese_tts/train.py` | Training loop; writes `model.pt` + `config.json` |
| `burmese_tts/synthesize.py` | `Synthesizer` class and CLI |

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest -q          # 12 tests, about 5 s on CPU
```

## Train

Create a manifest (see `data/manifest_example.csv`): `audio,text,style`, with
audio paths relative to the manifest, 22.05 kHz mono WAV, and transcripts that
match the audio exactly.

```bash
python -m burmese_tts.train --manifest data/manifest.csv --out runs/my_voice \
    --epochs 200 --batch-size 8
```

The `style` column defines the voice styles. `neutral` is the default style when
present.

## Synthesize

```bash
python -m burmese_tts.synthesize --ckpt runs/my_voice --list-styles
python -m burmese_tts.synthesize --ckpt runs/my_voice \
    --text "ဒီနေ့ ရာသီဥတု အရမ်းကောင်းတယ်။" --style happy --speed 1.0 --out out/hello.wav
```

From Python:

```python
from burmese_tts.synthesize import Synthesizer
import soundfile as sf

tts = Synthesizer("runs/my_voice")
wav, sr = tts.synthesize("ကျေးဇူးတင်ပါတယ်", style="neutral", speed=1.0)
sf.write("thanks.wav", wav, sr)
```

`speed` above 1 shortens the speech and below 1 lengthens it.

## Known limitations

- **No trained Burmese voice in this repo.** The tests use synthetic tones; they
  check the code paths, not speech quality.
- **Griffin-Lim vocoder.** Intelligible but buzzy. A neural vocoder is the
  planned upgrade behind `logmel_to_wav`.
- **Numbers are not verbalised.** espeak reads Arabic digits poorly (for example
  `2026`). Write numbers out in Burmese until number handling is added.
- **espeak Burmese is rule-based.** Some phoneme clusters are approximate. Fixes
  belong in the frontend, not the model.
- **Styles need labelled data.** A style with little or no recording will sound
  like the others.
- Hugging Face downloads were blocked in the build environment, so no pretrained
  TTS weights (Kokoro, Qwen3-TTS) are used.

## Layout

```
burmese_tts/   package
tests/         pytest suite (frontend, MAS, model, end-to-end)
data/          manifest example (audio is not committed)
docs/          research notes and design decisions
```
