"""tenhz-af v2: single-lead AF detector on a 10 Hz min-max representation of the ECG. See v2/MODEL_CARD.md."""
from .pipeline import detect

MODEL_SHA256 = "a744899379230e320a192c382b80aea9f79a21bc1195fdfbdacc99f9bce0e006"   # v2/model.json
__all__ = ["detect", "MODEL_SHA256"]
