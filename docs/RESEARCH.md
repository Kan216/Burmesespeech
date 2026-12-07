# Research notes: lightweight Burmese text-to-speech

Status legend: **verified** = checked in this repo's environment; **recalled** = from
background knowledge, not re-checked here. Check licences and model cards before
any real use.

## 1. What the environment allows (verified)

| Resource | Status |
| --- | --- |
| PyPI | reachable (torch, librosa, espeakng-loader installed) |
| GitHub | reachable via git |
| Hugging Face (model weights and datasets) | **blocked** by the egress proxy (403) |
| Apt mirrors | blocked |
| GPU | none (4 vCPU, 15 GB RAM) |

Consequence: pretrained TTS weights (Kokoro, Qwen3-TTS, Piper voices) and public
Burmese speech corpora cannot be fetched from this sandbox. Anything trained here
needs audio supplied by the project owner.

## 2. Burmese grapheme-to-phoneme (verified)

espeak-ng ships a Burmese voice (`my`). The `espeakng-loader` wheel bundles the
shared library and data, so no system package is needed. Sample output:

```
မင်္ဂလာပါ။ ကျွန်တော့်နာမည် နာရာ ပါ။  ->  mŋ ɡltspˈe _ tˈewan tˈau2 ntsmŋ ntsjts pˈe _
ဒီနေ့ ရာသီဥတု အရမ်းကောင်းတယ်။     ->  dˈi1nkeɜ jtsði1ˈuːtuɜ əjm kˈa2u2ŋ tj _
```

Findings:
- Rule-based, so it is usable but imperfect. Some clusters (`ntsmŋ`) look wrong
  and need listening tests before the model is trusted.
- Digits are read poorly (`2026` produces garbage). Burmese number verbalisation
  is **not implemented** yet.
- Adequate as a phoneme frontend for a model trained on the same output.
  Errors are learned consistently, and a later lexicon or rule fix can be
  applied without changing the model.

## 3. Options considered

| Option | Params | CPU inference | Voice styles | Data need | Fit |
| --- | --- | --- | --- | --- | --- |
| **A. Small acoustic model from scratch (chosen)** | ~3.8M (default config) | fast; real-time with headroom | learned style embedding per label | medium: single speaker, several hours per style, more for quality | matches "lightweight" and "train from scratch" |
| B. Fine-tune Kokoro-82M (base of the planned Nara Mini v1) | 82M | fine on CPU | style voice-packs (naturally fit) | lower per voice, but needs the weights | best quality per hour of data, but weights are unreachable here and training is heavy on CPU |
| C. Piper / VITS-family small voice | ~15–60M | real-time on low-end CPU | multi-speaker ID | medium-high | good deployment target; more code (adversarial training) |
| D. Qwen3-TTS (base of Howard 0.6B) | 0.6B | heavy | prompt/voice-based | low for cloning | not "lightweight"; use later for comparison |

Chosen: **A**. It is the only option that can be built and trained end to end
without downloading weights. Option B is the strongest later upgrade and should
be revisited once Hugging Face access or a mirror is available.

## 4. Design of the chosen model (recalled, implemented here)

- **Non-autoregressive, FastSpeech/Glow-TTS style.** No external aligner needed.
- **Monotonic alignment search (MAS, Glow-TTS).** The model learns a Gaussian
  prior per phoneme. MAS gives the best monotonic frame-to-phoneme path, which
  supplies durations during training. Implemented in `burmese_tts/mas.py` and
  tested against planted alignments.
- **Duration predictor** in log space, trained on MAS durations. Speed control
  scales predicted durations at inference.
- **Voice styles** are learned embeddings added to encoder and decoder inputs,
  selected by name. Styles are only as good as their labelled recordings: an
  untrained or under-recorded style will sound like the others.
- **Vocoder:** Griffin-Lim (no weights needed). It is intelligible but buzzy.
  Planned upgrade: a small neural vocoder (HiFi-GAN or Vocos class) swapped in
  behind `logmel_to_wav` without touching the acoustic model.
- **Frontend:** NFC normalisation, Myanmar digits to ASCII, clause split at
  Burmese and Latin punctuation (pauses as a learned symbol), espeak IPA,
  character-level vocabulary built from the training text.

Parameter count (verified): 3.84M for the default config (d=192, 4 encoder and
4 decoder layers, 80 mel bands, ~40 phoneme symbols).

## 5. Data (the real blocker)

Requirements for a first usable voice:
- one speaker, studio or quiet room, 22.05 kHz or 24 kHz mono WAV;
- transcripts that match the audio exactly, with Burmese punctuation
  (`။`, `၊`) because pauses come from it;
- style labels per utterance (`neutral`, `happy`, ...), with at least a few
  hours per style to make the style embedding meaningful (rule of thumb; verify
  with listening tests).

Sources to consider, each needing a licence check: the project's own recordings
of the Nara and Howard voices (already in the plan), a permissively licensed
Burmese corpus downloaded outside this sandbox, or new recordings.

## 6. What the tests do and do not show (verified)

- 12 tests pass: frontend, MAS correctness, model shapes and speed control,
  and an end-to-end train -> checkpoint -> WAV run.
- Training on synthetic sine-tone clips falls steadily (mean loss 10.2 at epoch 6
  to 2.4 at epoch 60). This shows the optimisation works, not that the voice is
  good.
- CPU synthesis of a short sentence takes about 2.7 s including process
  start-up.
- No claim is made about Burmese naturalness: no real Burmese audio was used.

## 7. Next steps

1. Get a labelled Burmese dataset (owner-supplied) and build a manifest.
2. Train the default model; judge intelligibility with a short listening test.
3. Replace Griffin-Lim with a small neural vocoder.
4. Add Burmese number reading and a pronunciation fix-up table for espeak errors.
5. Compare against Option B (Kokoro fine-tune) on the same data.
