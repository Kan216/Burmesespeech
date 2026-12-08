"""Burmese text frontend: normalisation, espeak-ng grapheme-to-phoneme and vocabulary.

Pipeline: raw Burmese text -> normalise (Unicode NFC, Myanmar digits -> ASCII)
-> split into clauses at Burmese/Latin punctuation (punctuation becomes a PAUSE
token) -> espeak-ng ``my`` voice gives IPA per clause -> character-level
phoneme ids via :class:`Vocab`.

espeak-ng is loaded through the ``espeakng-loader`` wheel (bundles the shared
library and data), so no system package is needed.
"""

from __future__ import annotations

import ctypes
import json
import re
import threading
import unicodedata
from pathlib import Path

import espeakng_loader

PAD = "<pad>"
UNK = "<unk>"
PAUSE = "_"  # inserted at punctuation; a learned pause symbol
WORD_SEP = " "  # espeak word boundary, kept as a symbol

_MY_DIGITS = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")
_PUNCT = "။၊!?;:,.…"
_CLAUSE_RE = re.compile("([" + re.escape(_PUNCT) + "]+)")
_PUNCT_ONLY_RE = re.compile("^[" + re.escape(_PUNCT) + "]+$")

_ESPEAK_INIT_SYNCHRONOUS = 2
_ESPEAK_CHARS_UTF8 = 1
_ESPEAK_PHONEMES_IPA = 0x02


def normalize(text: str) -> str:
    """Unicode-normalise, map Myanmar digits to ASCII and collapse whitespace."""
    text = unicodedata.normalize("NFC", text).translate(_MY_DIGITS)
    text = text.replace(PAUSE, " ")  # '_' is reserved for pauses
    return re.sub(r"\s+", " ", text).strip()


def split_clauses(text: str) -> list[str]:
    """Split normalised text into speakable clauses; punctuation runs become PAUSE."""
    clauses: list[str] = []
    for piece in _CLAUSE_RE.split(normalize(text)):
        piece = piece.strip()
        if not piece:
            continue
        clauses.append(PAUSE if _PUNCT_ONLY_RE.match(piece) else piece)
    return clauses


class EspeakG2P:
    """Thin ctypes wrapper around espeak-ng's ``espeak_TextToPhonemes``."""

    _lib: ctypes.CDLL | None = None
    _lock = threading.Lock()

    def __init__(self, voice: str = "my") -> None:
        with EspeakG2P._lock:
            if EspeakG2P._lib is None:
                lib = ctypes.cdll.LoadLibrary(espeakng_loader.get_library_path())
                rc = lib.espeak_Initialize(
                    _ESPEAK_INIT_SYNCHRONOUS, 0, espeakng_loader.get_data_path().encode(), 0
                )
                if rc < 0:
                    raise RuntimeError("espeak-ng failed to initialise")
                lib.espeak_TextToPhonemes.restype = ctypes.c_char_p
                lib.espeak_TextToPhonemes.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                EspeakG2P._lib = lib
            if EspeakG2P._lib.espeak_SetVoiceByName(voice.encode()) != 0:
                raise RuntimeError(f"espeak-ng voice '{voice}' not available")
        self.voice = voice

    def phonemize_clause(self, text: str) -> str:
        """Return space-separated IPA for one clause (no punctuation).

        Words are sent to espeak one at a time: a long Burmese clause in a
        single call overflows a fixed buffer inside espeak-ng and aborts the
        process. Per-word output matches whole-clause output (espeak treats
        each space-separated token as a word either way).
        """
        return " ".join(p for p in (self._phonemize(w) for w in text.split()) if p)

    def _phonemize(self, text: str) -> str:
        lib = EspeakG2P._lib
        assert lib is not None
        buf = ctypes.create_string_buffer(text.encode("utf-8"))  # must outlive the loop
        holder = ctypes.c_void_p(ctypes.addressof(buf))
        pieces: list[str] = []
        while holder.value:
            res = lib.espeak_TextToPhonemes(
                ctypes.byref(holder), _ESPEAK_CHARS_UTF8, _ESPEAK_PHONEMES_IPA
            )
            if not res:
                break
            pieces.append(res.decode("utf-8"))
        return " ".join(" ".join(pieces).split())


class Frontend:
    """Text -> IPA string. Uses the same path for training and inference."""

    def __init__(self, voice: str = "my") -> None:
        self.g2p = EspeakG2P(voice)

    def to_ipa(self, text: str) -> str:
        parts: list[str] = []
        for clause in split_clauses(text):
            if clause == PAUSE:
                parts.append(PAUSE)
            else:
                ipa = self.g2p.phonemize_clause(clause)
                if ipa:
                    parts.append(ipa)
        return " ".join(" ".join(parts).split())


class Vocab:
    """Character-level symbol inventory over IPA strings."""

    def __init__(self, symbols: list[str]) -> None:
        ordered = [PAD, UNK] + [s for s in symbols if s not in (PAD, UNK)]
        self.symbols = ordered
        self.index = {s: i for i, s in enumerate(ordered)}

    @classmethod
    def from_ipa_strings(cls, ipa_strings: list[str]) -> "Vocab":
        chars = {ch for s in ipa_strings for ch in s}
        chars.update({PAUSE, WORD_SEP})
        return cls(sorted(chars))

    def __len__(self) -> int:
        return len(self.symbols)

    def encode(self, ipa: str) -> list[int]:
        unk = self.index[UNK]
        return [self.index.get(ch, unk) for ch in ipa]

    def to_json(self) -> list[str]:
        return list(self.symbols)

    @classmethod
    def from_json(cls, symbols: list[str]) -> "Vocab":
        return cls([s for s in symbols if s not in (PAD, UNK)])


def save_frontend_vocab(vocab: Vocab, path: str | Path) -> None:
    Path(path).write_text(json.dumps(vocab.to_json(), ensure_ascii=False, indent=1), encoding="utf-8")


def load_frontend_vocab(path: str | Path) -> Vocab:
    return Vocab.from_json(json.loads(Path(path).read_text(encoding="utf-8")))
