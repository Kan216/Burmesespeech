"""Helpers for the MMS Burmese fine-tune, called by the PowerShell scripts.

    python finetune/tools.py check-vocab --base <base model dir> --dataset <dataset dir>
    python finetune/tools.py write-config --base ... --dataset ... --out ... --config <path>
    python finetune/tools.py speak --model <finetuned dir> --text-file hello.txt --out hello.wav
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _uroman_path() -> str | None:
    return os.environ.get("UROMAN")


def uromanize(text: str) -> str:
    """Romanise like finetune-hf-vits does (perl uroman.pl), for models with is_uroman."""
    path = _uroman_path()
    if not path:
        sys.exit("this model needs uroman: run setup_windows.ps1 again, it sets UROMAN")
    script = os.path.join(path, "bin", "uroman.pl")
    out = subprocess.run(["perl", script], input=text.encode("utf-8"), capture_output=True, check=True)
    return out.stdout.decode("utf-8").rstrip("\n")


def check_vocab(base: Path, dataset: Path) -> None:
    """Report transcript characters the MMS tokenizer would silently drop."""
    tok_cfg = json.loads((base / "tokenizer_config.json").read_text(encoding="utf-8"))
    vocab = json.loads((base / "vocab.json").read_text(encoding="utf-8"))
    is_uroman = bool(tok_cfg.get("is_uroman"))
    print(f"is_uroman: {is_uroman}")
    with (dataset / "metadata.csv").open(encoding="utf-8", newline="") as fh:
        texts = [r["text"] for r in csv.DictReader(fh)]
    if is_uroman:
        print("text is romanised before tokenising; checking the romanised form")
        texts = [uromanize(t) for t in texts]
    lower = tok_cfg.get("do_lower_case", False)
    unknown: dict[str, int] = {}
    total = 0
    for t in texts:
        for ch in (t.lower() if lower else t):
            total += 1
            if ch not in vocab:
                unknown[ch] = unknown.get(ch, 0) + 1
    share = sum(unknown.values()) / max(total, 1)
    print(f"characters not in the model vocabulary: {share:.1%} of all characters")
    for ch, n in sorted(unknown.items(), key=lambda kv: -kv[1])[:20]:
        print(f"  U+{ord(ch):04X} {ch!r}: {n}")
    if share > 0.05:
        print("WARNING: more than 5% of the text would be dropped; tell Claude before training")


def write_config(base: Path, dataset: Path, out: Path, config: Path) -> None:
    text = (HERE / "finetune_mms_mya.json").read_text(encoding="utf-8")
    for key, val in {"__BASE__": base, "__DATASET__": dataset, "__OUT__": out}.items():
        text = text.replace(key, val.as_posix())
    json.loads(text)  # must still be valid JSON
    config.write_text(text, encoding="utf-8")
    print(f"wrote {config}")


def speak(model: Path, text: str, out: Path, device: str) -> None:
    import scipy.io.wavfile
    import torch
    from transformers import VitsModel, VitsTokenizer

    tok = VitsTokenizer.from_pretrained(model)
    net = VitsModel.from_pretrained(model).to(device).eval()
    if getattr(tok, "is_uroman", False):
        text = uromanize(text)
    inputs = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        wav = net(**inputs).waveform[0].float().cpu().numpy()
    out.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.wavfile.write(out, net.config.sampling_rate, wav)
    print(f"wrote {out} ({len(wav) / net.config.sampling_rate:.2f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("check-vocab")
    a.add_argument("--base", type=Path, required=True)
    a.add_argument("--dataset", type=Path, required=True)
    b = sub.add_parser("write-config")
    for k in ("base", "dataset", "out", "config"):
        b.add_argument(f"--{k}", type=Path, required=True)
    c = sub.add_parser("speak")
    c.add_argument("--model", type=Path, required=True)
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--text-file", type=Path)
    c.add_argument("--out", type=Path, default=Path("output.wav"))
    c.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.cmd == "check-vocab":
        check_vocab(args.base, args.dataset)
    elif args.cmd == "write-config":
        write_config(args.base, args.dataset, args.out, args.config)
    else:
        text = args.text if args.text else args.text_file.read_text(encoding="utf-8-sig").strip()
        speak(args.model, text, args.out, args.device)


if __name__ == "__main__":
    main()
