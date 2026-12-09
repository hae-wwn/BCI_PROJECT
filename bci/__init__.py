"""BCI_PROJECT — Unicorn EEG left/right arm movement-intent decoding.

The same modules are used by the real-time GUI (bci.gui) and by offline
analysis scripts, so a pipeline tuned offline behaves identically online.
"""
from .constants import CH_NAMES, FS
from .config import PipelineConfig
from .recording import Recording, Trial

__all__ = ["CH_NAMES", "FS", "PipelineConfig", "Recording", "Trial"]
__version__ = "0.4.0"
