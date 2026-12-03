"""tenhz-af v2: model file hash, and one synthetic recording end to end (regular half, irregular half).
Run:  python tests/test_v2.py"""
import hashlib, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import v2
from v2 import core


def synthetic(fs=250, minutes=40, seed=1):
    rng = np.random.default_rng(seed); n = int(minutes * 60 * fs); half = n / fs / 2
    x = 0.02 * rng.standard_normal(n) + 0.05 * np.sin(2 * np.pi * 0.3 * np.arange(n) / fs)
    t, bt = 1.0, []
    while t < n / fs - 2:
        t += 0.85 + 0.015 * rng.standard_normal() if t < half else rng.uniform(0.35, 1.1); bt.append(t)
    tt = np.arange(-int(0.1 * fs), int(0.1 * fs)) / fs; tpl = np.exp(-0.5 * (tt / 0.012) ** 2) - 0.35 * np.exp(-0.5 * ((tt - 0.02) / 0.02) ** 2)
    for b in bt:
        lo = int(b * fs) - len(tpl) // 2
        if 0 <= lo and lo + len(tpl) < n:
            x[lo:lo + len(tpl)] += tpl
    return x, fs, half


def main():
    h = hashlib.sha256(open(core.MODEL_FILE, "rb").read()).hexdigest()
    assert h == v2.MODEL_SHA256, f"v2/model.json changed: {h}"
    x, fs, half = synthetic(); out = v2.detect(x, fs)
    assert len(out["af"]) > 20, len(out["af"])
    reg = out["af"][out["t_end"] < half]; irr = out["af"][out["t_start"] > half]
    assert reg.mean() < 0.1 and irr.mean() > 0.9, (reg.mean(), irr.mean())
    assert 0.3 < out["af_burden"] < 0.7, out["af_burden"]
    print(f"ok: model hash, {len(out['af'])} windows, AF share regular half {reg.mean():.2f}, irregular half {irr.mean():.2f}")


if __name__ == "__main__":
    main()
