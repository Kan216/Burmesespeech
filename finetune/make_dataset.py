"""Build the MMS fine-tuning dataset from the raw takes and the reviewed clip times.

Reads ``data/dataset/segments.csv`` (clip times per take) and the original
recordings in ``data/raw/<take>.wav``, cuts 16 kHz mono 16-bit clips (the MMS
rate) and writes an audiofolder dataset that ``datasets.load_dataset`` reads
directly::

    <out>/metadata.csv     file_name,text
    <out>/clips/*.wav

Clips whose text contains digits are skipped: the MMS character vocabulary has
no digits, so those words would be silently dropped from the text while still
being spoken in the audio.

Run from the repository root::

    python finetune/make_dataset.py --out "D:/ai workflow/mms_mya_dataset"
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import librosa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from burmese_tts.segment import write_clips  # noqa: E402
from burmese_tts.text import normalize  # noqa: E402

MMS_SR = 16000


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segments", type=Path, default=ROOT / "data/dataset/segments.csv")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw", help="folder with <take>.wav originals")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    takes: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    with args.segments.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            take = Path(r["audio"]).stem.rsplit("_", 1)[0]
            takes[take].append((float(r["start"]), float(r["end"]), r["text"]))

    rows, skipped, total = [], 0, 0.0
    for take, segs in takes.items():
        wav_path = args.raw / f"{take}.wav"
        if not wav_path.exists():
            sys.exit(f"missing recording {wav_path} (needed for {len(segs)} clips)")
        keep = [s for s in segs if not re.search(r"[0-9]", normalize(s[2]))]
        skipped += len(segs) - len(keep)
        wav, sr = librosa.load(str(wav_path), sr=None, mono=True)
        out_rows = write_clips(wav, sr, keep, take, "neutral", args.out, target_sr=MMS_SR)
        for r in out_rows:
            src = args.out / r["audio"]
            dst = args.out / "clips" / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.replace(dst)
            rows.append({"file_name": f"clips/{dst.name}", "text": r["text"]})
            total += r["end"] - r["start"]
    (args.out / "wavs").rmdir() if (args.out / "wavs").exists() else None

    with (args.out / "metadata.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file_name", "text"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} clips, {total / 60:.1f} min, {skipped} skipped (digits) -> {args.out}")


if __name__ == "__main__":
    main()
