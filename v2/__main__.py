"""Command line:  python -m v2 <record> [--lead 0] [--fs 250] [--out windows.csv]

<record>: a WFDB record (path without extension, or the .hea file), or a .npy / .csv file holding one lead in millivolts
(then --fs is required). Prints the AF burden and writes one row per 64-beat window: t_start_s, t_end_s, af."""
import argparse, os, sys
import numpy as np
from . import detect


def load(path, lead, fs):
    if path.endswith(".npy"):
        return np.load(path).astype(np.float64).ravel(), fs
    if path.endswith(".csv"):
        x = np.loadtxt(path, delimiter=",", ndmin=2)
        return x[:, lead if x.shape[1] > lead else 0].astype(np.float64), fs
    import wfdb
    r = wfdb.rdrecord(path[:-4] if path.endswith(".hea") else path, channels=[lead])
    return r.p_signal[:, 0].astype(np.float64), float(r.fs)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m v2", description="tenhz-af v2 AF detector (one ECG lead)")
    ap.add_argument("record"); ap.add_argument("--lead", type=int, default=0); ap.add_argument("--fs", type=float)
    ap.add_argument("--out", help="CSV of window decisions")
    a = ap.parse_args(argv)
    x, fs = load(a.record, a.lead, a.fs)
    if fs is None:
        sys.exit("--fs is required for .npy and .csv input")
    r = detect(np.nan_to_num(x), fs)
    print(f"{os.path.basename(a.record)}: {len(r['af'])} windows, {len(r['beats'])} beats, AF burden {100 * r['af_burden']:.1f}%")
    if a.out:
        np.savetxt(a.out, np.c_[r["t_start"], r["t_end"], r["af"].astype(int)], delimiter=",", fmt=["%.3f", "%.3f", "%d"],
                   header="t_start_s,t_end_s,af", comments="")


if __name__ == "__main__":
    main()
