"""tenhz-af v2.1: single-lead AF detector on a 10 Hz min-max representation of the ECG. See v2/MODEL_CARD.md."""
from .pipeline import detect

__version__ = "2.1"

MODEL_SHA256 = "f5de2e915c6ee51d54ba9096d244122d765400d7fe99d0880c026a2f50cae229"   # v2/model.json
__all__ = ["detect", "MODEL_SHA256"]
