"""End-to-end test on synthetic WFDB databases: ingest -> parallel extraction -> train -> test. Run:  python tests/test_synthetic.py"""
import os, sys, tempfile, textwrap
import numpy as np, wfdb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from afpipe import data, run


def make_record(folder, name, fs, minutes, rng):
    """Alternating sinus (regular RR) and AF-like (irregular RR) segments with R-wave-like pulses."""
    t_end, bt, marks, af = minutes * 60.0, [], [], False
    t = 1.0; seg_end = t + rng.uniform(150, 250); marks.append((0, "(N"))
    while t < t_end - 2:
        t += rng.uniform(0.35, 1.1) if af else 0.85 + 0.015 * rng.standard_normal()
        bt.append(t)
        if t > seg_end:
            af = not af; marks.append((int(t * fs), "(AFIB" if af else "(N")); seg_end = t + rng.uniform(150, 250)
    n = int(t_end * fs); x = 0.02 * rng.standard_normal(n) + 0.05 * np.sin(2 * np.pi * 0.3 * np.arange(n) / fs)
    tt = np.arange(-int(0.1 * fs), int(0.1 * fs)) / fs; tpl = np.exp(-0.5 * (tt / 0.012) ** 2) - 0.35 * np.exp(-0.5 * ((tt - 0.02) / 0.02) ** 2)
    for b in bt:
        i = int(b * fs); lo = i - len(tpl) // 2
        if lo >= 0 and lo + len(tpl) < n:
            x[lo:lo + len(tpl)] += 1.0 * tpl
    os.makedirs(folder, exist_ok=True)
    wfdb.wrsamp(name, fs=fs, units=["mV"], sig_name=["ECG"], p_signal=x[:, None], fmt=["16"], write_dir=folder)
    bs = np.array([int(b * fs) for b in bt]); wfdb.wrann(name, "qrs", bs, np.array(["N"] * len(bs)), fs=fs, write_dir=folder)
    wfdb.wrann(name, "atr", np.array([m[0] for m in marks]), np.array(["+"] * len(marks)), aux_note=[m[1] for m in marks], fs=fs, write_dir=folder)


def main():
    tmp = tempfile.mkdtemp(prefix="afpipe_test_"); rng = np.random.default_rng(1)
    for db, fs, nrec, mins in (("syn_train", 250, 8, 25), ("syn_a", 250, 4, 20), ("syn_b", 200, 4, 20)):
        for i in range(nrec):
            make_record(os.path.join(tmp, "raw", db), f"{i + 1:02d}", fs, mins, rng)
    cfg_text = textwrap.dedent(f"""
        run_name: test
        workers: 4
        paths: {{raw: {tmp}/raw, store: {tmp}/store, cache: {tmp}/cache, results: {tmp}/results}}
        detector: builtin
        databases:
          syn_train: {{source: manual, fmt: wfdb, lead: 0, beat_ext: qrs}}
          syn_a: {{source: manual, fmt: wfdb, lead: 0, beat_ext: qrs}}
          syn_b: {{source: manual, fmt: wfdb, lead: 0, beat_ext: qrs}}
        train: [syn_train]
        ensemble: {{n_juniors: 40}}
        eval: {{n_boot: 200}}
    """)
    cfgfile = os.path.join(tmp, "config.yaml"); open(cfgfile, "w").write(cfg_text)
    run.main(["run", "-c", cfgfile])
    import pandas as pd
    T = pd.read_csv(os.path.join(tmp, "results", "test", "summary.csv")).set_index("db")
    print("\nre-run test only (uses the caches and the saved model):"); run.main(["test", "-c", cfgfile])
    ok = all(T.loc[d, "f1"] > 90 for d in ("syn_a", "syn_b")) and T.loc["syn_train", "role"].startswith("train")
    print("\nSYNTHETIC TEST", "PASSED" if ok else "FAILED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
