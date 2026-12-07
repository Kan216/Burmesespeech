"""Lightweight Burmese text-to-speech with selectable voice styles."""

from typing import TYPE_CHECKING

from .audio import AudioConfig
from .model import BurmeseTTS, ModelConfig

if TYPE_CHECKING:  # imported lazily so `python -m burmese_tts.synthesize` runs cleanly
    from .synthesize import Synthesizer

__all__ = ["BurmeseTTS", "ModelConfig", "AudioConfig", "Synthesizer"]
__version__ = "0.1.0"


def __getattr__(name: str):
    if name == "Synthesizer":
        from .synthesize import Synthesizer

        return Synthesizer
    raise AttributeError(name)
