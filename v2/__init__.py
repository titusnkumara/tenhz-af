"""tenhz-af v2.2: single-lead AF detector on a 10 Hz min-max representation of the ECG. See v2/MODEL_CARD.md."""
from .pipeline import detect

__version__ = "2.2"

MODEL_SHA256 = "3558dfc26f5ab318fe6dfdb7bc4fc1bb058b420ea361605e18248a1ea0b7c81b"   # v2/model.json (v2.2)
MODEL_SHA256_V21 = "f5de2e915c6ee51d54ba9096d244122d765400d7fe99d0880c026a2f50cae229"   # v2/model_v2.1.json
__all__ = ["detect", "MODEL_SHA256"]
