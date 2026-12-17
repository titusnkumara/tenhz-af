"""Fit v2's timing evidence (unchanged from v2.1 to v2.2) on MITDB with added noise (the recipe of tools/train_guard.py):

    python -m v2.fit_timing [--config configs/paper.yaml] [--mitdb <dir>] [--nstdb <dir>] [--check]

46 MITDB recordings (118 and 119 left out: they are the base of the NSTDB test records), 8 noisy copies each, with
excerpts of the NSTDB noise-only recordings bw, em and ma at random SNR -6..24 dB (em excerpts avoid the stretches used in
118e*/119e*, so NSTDB stays a test set), same random seeds as the noise estimate. Each copy goes through v2's front end;
windows carry MITDB's AF labels. Timing evidence = logistic of AF on (c, amp), the MITDB prior removed (a log-likelihood
ratio). Prints the fit; --check compares it with v2/model.json."""
import argparse, json, os, sys
from multiprocessing import get_context
import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
_A = {}


def _init(cfg_path, mitdb, nst):
    import train_guard as tg
    from afpipe import data
    cfg = data.load_config(cfg_path); tg.init(cfg, "titen", mitdb, nst); _A.update(cfg=cfg, mitdb=mitdb)


def _job(task):
    import train_guard as tg
    from afpipe import data, sig
    from v2 import core, pipeline
    rec, k = task; cfg = _A["cfg"]; rng = np.random.default_rng(int(rec) * 100 + k)
    x, _ = tg.synth(rec, rng)
    beats, si, sv = sig.detect_record(x, tg.FS, pipeline.SPARSE, tg._G["det"])
    d = cfg["databases"]["mitdb"]; ann = data.convert(d, rec, dict(data.list_records(d, _A["mitdb"]))[rec]); ann.pop("sig")
    nw = sig.n_windows(beats, 64)
    if nw == 0:
        return np.zeros((0, 3))
    y = sig.window_labels(beats, nw, 64, ann); c, amp = core.timing_features(beats, si, sv, float(tg.FS), nw); m = y[:nw] >= 0
    return np.c_[c[m], amp[m], y[:nw][m]]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=os.path.join(ROOT, "configs", "paper.yaml"))
    ap.add_argument("--mitdb"); ap.add_argument("--nstdb"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    from afpipe import data
    cfg = data.load_config(a.config); mitdb = a.mitdb or os.path.join(cfg["paths"]["raw"], "mitdb"); nst = a.nstdb or os.path.join(cfg["paths"]["raw"], "nstdb")
    recs = [r for r in open(os.path.join(mitdb, "RECORDS")).read().split() if r not in ("118", "119")]
    with get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=(a.config, mitdb, nst)) as p:
        R = np.vstack(p.map(_job, [(r, k) for r in recs for k in range(8)], chunksize=1))
    C, A, Y = R[:, 0], R[:, 1], R[:, 2]; prior = float(np.log(Y.mean() / (1 - Y.mean()))); ok = np.isfinite(C)
    X = np.c_[C, A]; mu = X[ok].mean(0); sd = X[ok].std(0); S = np.where(ok[:, None], (np.nan_to_num(X) - mu) / sd, 0.0)

    def nll(w):
        t = w[0] * ok + S @ w[1:] + (~ok) * prior; q = 1 / (1 + np.exp(-t))
        return -(Y * np.log(q + 1e-12) + (1 - Y) * np.log(1 - q + 1e-12)).sum() + 1e-3 * (w[1:] ** 2).sum()
    w = minimize(nll, np.zeros(3), method="BFGS").x
    fit = dict(b0=float(w[0] - prior), b_c=float(w[1]), b_amp=float(w[2]), mu=mu.tolist(), sd=sd.tolist())
    print(f"{len(Y)} windows ({int(Y.sum())} AF); timing evidence: b0 {fit['b0']:.4f}, b_c {fit['b_c']:.4f}, b_amp {fit['b_amp']:.4f} per SD")
    if a.check:
        from v2 import core
        ref = core.TM["lr"]; d = max(abs(np.r_[fit[k]] - np.r_[ref[k]]).max() for k in ("b0", "b_c", "b_amp", "mu", "sd"))
        print(f"largest difference from v2/model.json: {d:.2e}"); return 0 if d < 1e-3 else 1
    print(json.dumps(fit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
