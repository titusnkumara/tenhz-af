"""Server rebuild: python server_export.py <tenhz-af dir> <cfg yaml> <out dir> <db> [...]. Same export as on the laptop:
afpipe.data.convert -> int16 at 1 uV, compressed, with annotations."""
import os, sys, glob, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
TAF, CFG = sys.argv[1], sys.argv[2]; sys.path.insert(0, TAF)
from afpipe import data


def save(out, db, name, sig, ann):
    x = np.clip(np.round(np.asarray(sig, np.float64) * 1000.0), -32767, 32767).astype(np.int16)
    keep = {k: ann[k] for k in ("ref_beats", "ref_af", "first_mark", "af_start", "af_end", "fs", "mode", "group") if k in ann}
    np.savez_compressed(os.path.join(out, db, name + ".npz"), sig_uv=x, **{k: np.asarray(v) for k, v in keep.items()})


def one(a):
    out, db, name, loc = a; f = os.path.join(out, db, name + ".npz")
    if os.path.exists(f): return name
    try:
        cfg = data.load_config(CFG); r = data.convert(cfg["databases"][db], name, loc); save(out, db, name, r.pop("sig"), r)
    except Exception as e:
        print(f"[{db}] {name} FAILED {e!r}", flush=True)
    return name


if __name__ == "__main__":
    out = sys.argv[3]; t0 = time.time(); cfg = data.load_config(CFG)
    for db in sys.argv[4:]:
        os.makedirs(os.path.join(out, db), exist_ok=True); d = cfg["databases"][db]
        recs = data.list_records(d, os.path.join(cfg["paths"]["raw"], db)); nw = 6 if db in ("lithuania", "iridia") else 24
        with ProcessPoolExecutor(nw) as ex: list(ex.map(one, [(out, db, n, loc) for n, loc in recs]))
        print(db, len(glob.glob(os.path.join(out, db, "*.npz"))), "records", f"{time.time() - t0:.0f}s", flush=True)
