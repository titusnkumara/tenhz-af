"""Merge the outputs of run_ecgfounder.py / run_hong.py into <results>/competitors/<db>.csv.gz, next to the ArNet rows.
python to_competitors.py <results/competitors dir> <ECGFounder outputs dir> <HongNet1D outputs dir> [db ...]
Rows of a model already present in a file are replaced (idempotent). Kept columns: model, record, window, t_start, t_end,
label, proba, pred (pred = the released rule: ECGFounder max(p(AF), p(AFL)) >= 0.5, Net1D p(A) >= 0.5, as written by the runners)."""
import os, sys, pandas as pd

COLS = ["model", "record", "window", "t_start", "t_end", "label", "proba", "pred"]
DBS = ["afdb", "ltaf", "shdb", "sph", "sphdb", "iridia", "lithuania", "nsrdb", "nstdb", "cinc2017"]

if __name__ == "__main__":
    comp, ef, hn = sys.argv[1:4]; dbs = sys.argv[4:] or DBS
    for db in dbs:
        f = os.path.join(comp, f"{db}.csv.gz"); T = pd.read_csv(f, dtype={"record": str}) if os.path.exists(f) else pd.DataFrame(columns=COLS)
        new = [pd.read_csv(os.path.join(d, f"{db}.csv.gz"), dtype={"record": str})[COLS] for d in (ef, hn)]
        T = pd.concat([T[~T.model.isin(set(pd.concat(new).model))]] + new, ignore_index=True); T.to_csv(f, index=False)
        print(db, T.groupby("model").size().to_dict(), flush=True)
