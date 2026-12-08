# Burmese TTS (lightweight)

Text in Burmese script goes in, a WAV comes out, with selectable voice styles.
The model is a small non-autoregressive network (~3.8M parameters by default)
trained from scratch on a Burmese manifest, using espeak-ng for phonemes.

**Status: pipeline complete, no trained Burmese voice yet.** The code, tests and
checkpoint format work end to end. Real speech quality needs a labelled Burmese
dataset, which is not in this repo. See [docs/RESEARCH.md](docs/RESEARCH.md) for
the options, the measurements and the next steps.

## Fine-tuning on a GPU (recommended)

For a natural-sounding voice from a few minutes of audio, fine-tune Meta's MMS
Burmese model on your clips: see [finetune/README.md](finetune/README.md)
(Windows, NVIDIA GPU). The from-scratch model below needs hours of audio.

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
| `burmese_tts/segment.py` | Cuts a long take + transcript into sentence clips and a manifest |
| `burmese_tts/train.py` | Training loop; writes `model.pt` + `config.json` |
| `burmese_tts/synthesize.py` | `Synthesizer` class and CLI |

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest -q          # 15 tests, about 10 s on CPU
```

## Turning a long recording into training clips

Most recordings are one long take per script. `burmese_tts.segment` splits the
transcript into sentences at `။`, finds the pauses in the audio, and picks the
pause for each sentence end so that each clip's length fits the sentence's
length. It writes 22.05 kHz clips, `manifest.csv` and `segments.csv` (start and
end time per clip, for review).

```bash
python -m burmese_tts.segment --audio data/raw/no_phone_era.wav \
    --text data/transcripts/no_phone_era.txt --name no_phone_era --out data/dataset
```

It guesses; it does not force-align. Listen to the clips, fix wrong times in
`data/dataset/segments.csv`, then cut again from your times:

```bash
python -m burmese_tts.segment --audio data/raw/no_phone_era.wav \
    --segments data/dataset/segments.csv --name no_phone_era --out data/dataset
```

Committed so far: transcripts in `data/transcripts/` and the clip list in
`data/dataset/` (two takes, 16 clips, 94 s). WAVs are not committed; put the
originals in `data/raw/` and rerun the commands above to rebuild the clips.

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
