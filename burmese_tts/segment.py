"""Cut a long recording plus its transcript into sentence-level training clips.

The recordings people have are usually one long take per script. The trainer
wants one short clip per row, so this module:

1. splits the transcript into sentences at ``။`` (and ``?``/``!``);
2. finds pauses in the audio (frames whose energy is well below the speech level);
3. picks one pause per sentence boundary with dynamic programming, so that each
   clip's length is as close as possible to the length its character count
   predicts (speaking rate is estimated from the whole take);
4. trims, resamples to the model rate (22.05 kHz mono) and writes the clips plus
   ``manifest.csv`` and ``segments.csv`` (start/end times for manual review).

This is a heuristic, not forced alignment: listen to the clips and fix the
times in ``segments.csv`` when a boundary is off, then rerun with
``--segments`` to cut from the reviewed times.

CLI::

    python -m burmese_tts.segment --audio take.wav --text take.txt \
        --name no_phone_era --style neutral --out data/dataset
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .text import normalize

_SENT_END = re.compile(r"(?<=[။?!])\s*")
_HOP_S = 0.01


@dataclass
class Pause:
    start: float
    end: float

    @property
    def mid(self) -> float:
        return 0.5 * (self.start + self.end)

    @property
    def length(self) -> float:
        return self.end - self.start


def split_sentences(text: str) -> list[str]:
    """Split a transcript into sentences, keeping the final punctuation."""
    flat = normalize(text.replace("\n", " "))
    return [s.strip() for s in _SENT_END.split(flat) if s.strip()]


def spoken_length(sentence: str) -> int:
    """Characters that take time to say (letters and marks, not spaces/punctuation)."""
    return sum(1 for ch in sentence if not ch.isspace() and ch not in "။၊.,?!…")


def find_pauses(wav: np.ndarray, sr: int, min_pause: float = 0.15, drop_db: float = 30.0) -> list[Pause]:
    """Stretches at least ``min_pause`` s long whose energy is ``drop_db`` below the loud frames."""
    hop = int(sr * _HOP_S)
    rms = librosa.feature.rms(y=wav, frame_length=4 * hop, hop_length=hop)[0]
    db = 20 * np.log10(rms + 1e-9)
    quiet = db < np.percentile(db, 95) - drop_db
    pauses: list[Pause] = []
    i = 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - i) * _HOP_S >= min_pause:
                pauses.append(Pause(i * _HOP_S, j * _HOP_S))
            i = j
        else:
            i += 1
    return pauses


def choose_boundaries(
    weights: list[int], pauses: list[Pause], speech_start: float, speech_end: float
) -> list[Pause]:
    """Pick ``len(weights) - 1`` pauses, in order, that best split the take by ``weights``.

    Cost of a clip is the squared log ratio between its duration and the
    duration its weight predicts; longer pauses get a small bonus because
    sentence ends are usually the longest breaks.
    """
    n = len(weights)
    inner = [p for p in pauses if speech_start < p.mid < speech_end]
    if n == 1:
        return []
    if len(inner) < n - 1:
        raise ValueError(f"{n} sentences but only {len(inner)} pauses; lower --drop-db or --min-pause")
    rate = (speech_end - speech_start) / sum(weights)  # seconds per character
    pts = [speech_start] + [p.mid for p in inner] + [speech_end]
    bonus = [0.0] + [min(p.length, 1.0) for p in inner] + [0.0]
    m = len(pts)
    inf = float("inf")
    # cost[k][j]: best cost with sentence k ending at point j
    cost = np.full((n, m), inf)
    back = np.zeros((n, m), dtype=int)

    def seg_cost(k: int, a: int, b: int) -> float:
        dur = pts[b] - pts[a]
        if dur <= 0:
            return inf
        expect = weights[k] * rate
        return float(np.log(dur / expect) ** 2) - 0.3 * bonus[b]

    for b in range(1, m):
        cost[0][b] = seg_cost(0, 0, b)
    for k in range(1, n):
        for b in range(k + 1, m):
            best, arg = inf, 0
            for a in range(k, b):
                c = cost[k - 1][a] + seg_cost(k, a, b)
                if c < best:
                    best, arg = c, a
            cost[k][b], back[k][b] = best, arg
    # last sentence must end at speech_end
    idx, chosen = m - 1, []
    for k in range(n - 1, 0, -1):
        idx = back[k][idx]
        chosen.append(inner[idx - 1])
    return chosen[::-1]


def segment_take(
    audio: Path, text: str, min_pause: float = 0.15, drop_db: float = 30.0
) -> tuple[np.ndarray, int, list[tuple[float, float, str]]]:
    """Return the audio, its rate and ``(start, end, sentence)`` per sentence."""
    wav, sr = librosa.load(str(audio), sr=None, mono=True)
    sentences = split_sentences(text)
    pauses = find_pauses(wav, sr, min_pause, drop_db)
    total = len(wav) / sr
    speech_start = pauses[0].end if pauses and pauses[0].start <= 0.02 else 0.0
    speech_end = pauses[-1].start if pauses and pauses[-1].end >= total - 0.02 else total
    cuts = choose_boundaries([spoken_length(s) for s in sentences], pauses, speech_start, speech_end)
    edges = [speech_start] + [p.mid for p in cuts] + [speech_end]
    segs = [(edges[i], edges[i + 1], s) for i, s in enumerate(sentences)]
    return wav, sr, segs


def write_clips(
    wav: np.ndarray,
    sr: int,
    segs: list[tuple[float, float, str]],
    name: str,
    style: str,
    out: Path,
    target_sr: int = 22050,
    pad: float = 0.1,
) -> list[dict]:
    """Write one WAV per segment under ``out/wavs`` and return manifest rows."""
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (start, end, sentence) in enumerate(segs, 1):
        a = max(0, int(start * sr))
        b = min(len(wav), int(end * sr))
        clip, _ = librosa.effects.trim(wav[a:b], top_db=35)
        clip = librosa.resample(clip, orig_sr=sr, target_sr=target_sr)
        silence = np.zeros(int(pad * target_sr), dtype=clip.dtype)
        clip = np.concatenate([silence, clip, silence])
        peak = float(np.max(np.abs(clip))) or 1.0
        clip = clip * min(1.0, 0.95 / peak)
        rel = f"wavs/{name}_{i:03d}.wav"
        sf.write(out / rel, clip, target_sr, subtype="PCM_16")
        rows.append({"audio": rel, "text": sentence, "style": style,
                     "start": round(start, 2), "end": round(end, 2)})
    return rows


def _append_csv(path: Path, rows: list[dict], fields: list[str], replace_prefix: str) -> None:
    """Merge rows into a CSV, replacing earlier rows of the same take."""
    old: list[dict] = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as fh:
            old = [r for r in csv.DictReader(fh) if not r["audio"].startswith(replace_prefix)]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(old + rows)


def write_review(out: Path) -> Path:
    """Write ``review.html``: every clip with a player, its text and its times."""
    import html

    with (out / "segments.csv").open(encoding="utf-8", newline="") as fh:
        segs = list(csv.DictReader(fh))
    with (out / "manifest.csv").open(encoding="utf-8", newline="") as fh:
        in_manifest = {r["audio"] for r in csv.DictReader(fh)}
    rows = []
    for r in segs:
        note = "" if r["audio"] in in_manifest else "<b>not trained (has digits)</b>"
        rows.append(
            f"<tr><td>{html.escape(r['audio'])}<br>{r['start']}–{r['end']} s {note}</td>"
            f"<td><audio controls preload=none src='{html.escape(r['audio'])}'></audio></td>"
            f"<td lang=my>{html.escape(r['text'])}</td></tr>"
        )
    page = (
        "<!DOCTYPE html><meta charset=utf-8><title>Clip review</title>"
        "<style>body{font-family:sans-serif;margin:1.5rem}td{border-bottom:1px solid #ddd;"
        "padding:.4rem;vertical-align:top}td:last-child{font-size:1.1rem}</style>"
        "<h1>Clip review</h1><p>Play each clip. If the words heard do not match the text, "
        "fix its start/end in segments.csv and cut again with --segments.</p>"
        f"<table>{''.join(rows)}</table>"
    )
    path = out / "review.html"
    path.write_text(page, encoding="utf-8")
    return path


def read_segments(path: Path, name: str) -> list[tuple[float, float, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return [(float(r["start"]), float(r["end"]), r["text"])
                for r in csv.DictReader(fh) if Path(r["audio"]).stem.startswith(name + "_")]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True, type=Path)
    ap.add_argument("--text", type=Path, help="transcript file (UTF-8)")
    ap.add_argument("--segments", type=Path, help="reviewed segments.csv to cut from instead of guessing")
    ap.add_argument("--name", required=True, help="clip name prefix, e.g. no_phone_era")
    ap.add_argument("--style", default="neutral")
    ap.add_argument("--out", type=Path, default=Path("data/dataset"))
    ap.add_argument("--min-pause", type=float, default=0.15)
    ap.add_argument("--drop-db", type=float, default=30.0)
    args = ap.parse_args(argv)

    if args.segments:
        wav, sr = librosa.load(str(args.audio), sr=None, mono=True)
        segs = read_segments(args.segments, args.name)
    else:
        if not args.text:
            ap.error("--text is required unless --segments is given")
        wav, sr, segs = segment_take(args.audio, args.text.read_text(encoding="utf-8"),
                                     args.min_pause, args.drop_db)
    rows = write_clips(wav, sr, segs, args.name, args.style, args.out)
    prefix = f"wavs/{args.name}_"
    # Digits are not verbalised yet (espeak reads them badly), so clips whose
    # text has numbers stay in segments.csv but are left out of training.
    train_rows = [r for r in rows if not re.search(r"[0-9]", normalize(r["text"]))]
    for r in rows:
        if r not in train_rows:
            print(f"not in manifest (has digits): {r['audio']}")
    _append_csv(args.out / "manifest.csv", train_rows, ["audio", "text", "style"], prefix)
    _append_csv(args.out / "segments.csv", rows, ["audio", "start", "end", "text"], prefix)
    write_review(args.out)
    for r in rows:
        print(f"{r['audio']}  {r['start']:7.2f}-{r['end']:7.2f}  {r['text'][:40]}")
    print(f"{len(rows)} clips, {sum(r['end'] - r['start'] for r in rows):.1f} s -> {args.out}")


if __name__ == "__main__":
    main()
