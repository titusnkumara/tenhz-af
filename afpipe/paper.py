"""Tables and figures of the paper, computed from the trained seeds (experiment.py) and the competitor outputs
(competitors.py). Every function returns a DataFrame (or writes a figure) and documents its definition.
"""
import os
import numpy as np
import pandas as pd

from . import data, experiment as E, model as M, sig

NAMES = {"mitdb": "MITDB", "afdb": "AFDB", "ltaf": "LTAFDB", "shdb": "SHDB-AF", "sph": "SPH", "sphdb": "SPHDB", "iridia": "IRIDIA-AF",
         "lithuania": "Lithuania", "nsrdb": "NSRDB", "nstdb": "NSTDB", "cinc2017": "CinC 2017"}
AF_DBS = ["afdb", "ltaf", "shdb", "sph", "sphdb", "iridia", "lithuania"]
DEV_TIED = {"shdb"}                                   # assembled by the developers of ArNetECG / ArNet2
COMP = ["ArNetECG", "ArNet2"]                         # networks in the tables; set from cfg["competitors"] by set_competitors
HOME_NETS = ["ArNetECG", "ArNet2"]                    # the two networks of the SHDB-AF developers (Table S9 is defined for them)
DUPLICATED = {"ArNetECG", "ArNet2"}                   # networks fed lone windows as duplicated pairs (CinC 2017)
LABELS = {"HongNet1D": "Net1D"}                       # display names in figures


def set_competitors(names):
    """Set the competitor networks used by every table and figure (default ArNetECG, ArNet2)."""
    COMP[:] = list(names or ["ArNetECG", "ArNet2"])


def comp_title():
    return COMP[0] if len(COMP) == 1 else ", ".join(COMP[:-1]) + " and " + COMP[-1]


def _f1(c):
    return 200 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1e-12)


def _sp(c):
    return 100 * c[..., 3] / np.maximum(c[..., 3] + c[..., 1], 1e-12)


def style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                         "savefig.bbox": "tight", "figure.dpi": 100})


COLORS = {"ours": "#1f4e9c", "ArNetECG": "#e08a1e", "ArNet2": "#5aa05a", "ECGFounder": "#8e5aa8", "HongNet1D": "#a0a0a0"}


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    import matplotlib.pyplot as plt
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- data access
def load_competitors(cfg, db):
    f = os.path.join(cfg["paths"]["results"], "competitors", f"{db}.csv.gz")
    if not os.path.exists(f):
        return None
    T = pd.read_csv(f, dtype={"record": str}); return T[T.label >= 0]


def comp_counts(T, model):
    d = T[T.model == model]; y = d.label.values == 1; p = d.pred.values == 1
    g = pd.DataFrame(dict(record=d.record.values, tp=y & p, fp=~y & p, fn=y & ~p, tn=~y & ~p)).groupby("record").sum()
    return g.astype(float)


def our_counts(R):
    """Record x 4 counts averaged over seeds, and per seed (n_seeds, records, 4)."""
    C = np.stack([E.record_counts(R["D"], R["PRED"][i])[["tp", "fp", "fn", "tn"]].values for i in range(len(R["seeds"]))])
    return pd.DataFrame(C.mean(0), index=R["D"]["names"], columns=["tp", "fp", "fn", "tn"]), C


UNTEMPERED = "ours, no noise tempering"


def untempered_counts(cfg, R):
    """Per seed (n_seeds, records, 4) counts of our model with senior.temper switched off (same trained ensembles)."""
    S = dict(cfg["senior"], temper=None)
    return np.stack([E.record_counts(R["D"], M.predict_db(None, R["D"], S, p=R["P"][i])[1])[["tp", "fp", "fn", "tn"]].values
                     for i in range(len(R["seeds"]))])


# ----------------------------------------------------------------------------------------------- Table S1, S2
def table_s1(cfg, F, dbs):
    rows = []
    for db in dbs:
        m = data.manifest(cfg, db); D = F[db]; y = D["y"]
        rows.append(dict(database=NAMES.get(db, db), records=len(m["records"]), patients=len(set(m.get("groups", {}).values())) or len(m["records"]),
                         hours=round(m["hours"], 1), stored_fs=m["fs"], labelled_windows=len(y), af_windows=int(y.sum()),
                         af_percent=round(100 * float(y.mean()), 2) if len(y) else 0.0))
    return pd.DataFrame(rows)


def table_s2(summ):
    out = []
    for _, r in summ.iterrows():
        af = r.af_windows > 0
        out.append({"database": NAMES.get(r.db, r.db), "windows": r.windows, "AF windows": r.af_windows,
                    "Se (%)": f"{r.se_mean:.2f} ± {r.se_sd:.2f}" if af else "—", "Sp (%)": f"{r.sp_mean:.2f} ± {r.sp_sd:.2f}",
                    "PPV (%)": f"{r.ppv_mean:.2f} ± {r.ppv_sd:.2f}" if af else "—", "F1 (%)": f"{r.f1_mean:.2f} ± {r.f1_sd:.2f}" if af else "—",
                    "95% CI (patients)": f"{r.ci_lo:.2f}–{r.ci_hi:.2f}" + ("" if af else " (Sp)"),
                    "AUC": f"{r.auc_mean:.3f}" if af else "—"})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------- Table 1, Fig 2
def table_1(cfg, preds):
    """F1 of ours (mean over seeds) and of each ArNet model on its own windows, same label rule; NSRDB/NSTDB specificity.
    Differences: ours minus competitor, 95% CI from resampling records (patients on IRIDIA-AF) common to both (E.draws)."""
    rows = []; per_db = {}; tempered = bool(cfg["senior"].get("temper"))
    for db in [d for d in AF_DBS + ["nsrdb", "nstdb"] if d in preds]:
        R = preds[db]; ours, C = our_counts(R); g = E.groups(cfg, db); T = load_competitors(cfg, db)
        is_af = db not in E.AF_FREE; fn = _f1 if is_af else _sp
        row = dict(database=NAMES[db], metric="F1" if is_af else "Sp", ours=float(np.mean([fn(c.sum(0)) for c in C])),
                   ours_sd=float(np.std([fn(c.sum(0)) for c in C], ddof=1)) if len(C) > 1 else 0.0)
        per_db[db] = {"ours": ours.sum().values}
        if tempered:                                      # the same ensembles without noise tempering, for disclosure
            CU = untempered_counts(cfg, R); row[UNTEMPERED] = float(np.mean([fn(c.sum(0)) for c in CU]))
            per_db[db][UNTEMPERED] = CU.mean(0).sum(0)
        for mname in COMP:
            if T is None or not (T.model == mname).any():
                row[mname] = np.nan; continue
            cc = comp_counts(T, mname); row[mname] = float(fn(cc.sum().values)); per_db[db][mname] = cc.sum().values
            common = [r for r in ours.index if r in cc.index]
            units = np.array([g.get(r, r) for r in common]); uu, inv = np.unique(units, return_inverse=True)
            a = np.zeros((len(uu), 4)); b = np.zeros((len(uu), 4)); np.add.at(a, inv, ours.loc[common].values); np.add.at(b, inv, cc.loc[common].values)
            idx = E.draws(cfg, len(uu)); d = fn(a[idx].sum(1)) - fn(b[idx].sum(1))
            row[f"ours−{mname}"] = float(fn(a.sum(0)) - fn(b.sum(0))); row[f"ours−{mname} 95% CI"] = f"[{np.nanpercentile(d, 2.5):+.2f}, {np.nanpercentile(d, 97.5):+.2f}]"
        rows.append(row)
    T1 = pd.DataFrame(rows)
    af = T1[T1.metric == "F1"]
    for label, sel in [("Mean of databases (all models present)", af.dropna(subset=COMP)),
                       ("Mean, developer-independent (excluding SHDB-AF)", af[af.database != NAMES["shdb"]].dropna(subset=COMP))]:
        T1 = pd.concat([T1, pd.DataFrame([dict(database=label + f" [{len(sel)}]", metric="F1", ours=sel.ours.mean(),
                                               **{m: sel[m].mean() for m in COMP + ([UNTEMPERED] if tempered else [])})])], ignore_index=True)
    keys = ["ours"] + COMP + ([UNTEMPERED] if tempered else [])
    pooled = {k: sum(per_db[d][k] for d in per_db if d not in E.AF_FREE and all(m in per_db[d] for m in COMP)) for k in keys}
    if all(isinstance(v, np.ndarray) for v in pooled.values()):
        T1 = pd.concat([T1, pd.DataFrame([dict(database="Pooled windows (dominated by the largest databases)", metric="F1",
                                               **{k: float(_f1(v)) for k, v in pooled.items()})])], ignore_index=True)
    return T1


def sampling_uncertainty(cfg, preds):
    """Patient-sampling uncertainty of all three models, from one joint bootstrap. Within each AF database, patients
    (recordings where no patient id exists) present for all three models are resampled with replacement; the same draw
    scores ours (counts averaged over seeds), ArNetECG and ArNet2. Databases are resampled independently. Per database:
    F1 (ours: mean over seeds, as in Table 1) and 95% CI of each model. Summary rows: equal-weight mean F1 of each model with its 95% CI, paired 95% CIs of the
    differences between means, and the share of draws in which each model has the highest mean ('first, %')."""
    models = ["ours"] + COMP; rows = []; B = {}
    for db in [d for d in AF_DBS if d in preds]:
        T = load_competitors(cfg, db)
        if T is None or not all((T.model == m).any() for m in COMP):
            continue
        ours, C = our_counts(preds[db]); cc = {m: comp_counts(T, m) for m in COMP}; g = E.groups(cfg, db)
        common = [r for r in ours.index if all(r in cc[m].index for m in COMP)]
        uu, inv = np.unique(np.array([g.get(r, r) for r in common]), return_inverse=True)
        X = {}
        for m in models:
            v = (ours if m == "ours" else cc[m]).loc[common][["tp", "fp", "fn", "tn"]].values
            X[m] = np.zeros((len(uu), 4)); np.add.at(X[m], inv, v)
        idx = E.draws(cfg, len(uu))
        row = dict(database=NAMES[db], units=len(uu))
        B[db] = {}
        for m in models:
            b = _f1(X[m][idx].sum(1)); B[db][m] = b; lo, hi = np.nanpercentile(b, [2.5, 97.5])
            row[m] = float(np.mean([_f1(c.sum(0)) for c in C]) if m == "ours" else _f1(X[m].sum(0))); row[f"{m} 95% CI"] = f"[{lo:.2f}, {hi:.2f}]"; row[f"{m} CI width"] = float(hi - lo)
        rows.append(row)
    import itertools
    pairs = [("ours", m) for m in COMP] + list(itertools.combinations(COMP, 2))
    for label, dbs in [("Mean, 7 AF databases", list(B)), ("Mean without SHDB-AF", [d for d in B if d != "shdb"])]:
        if not dbs:
            continue
        M_ = {m: np.mean([B[d][m] for d in dbs], 0) for m in models}
        row = dict(database=label + f" [{len(dbs)}]", units=sum(rows[[r["database"] for r in rows].index(NAMES[d])]["units"] for d in dbs))
        best = np.argmax(np.stack([M_[m] for m in models]), 0)
        for k, m in enumerate(models):
            lo, hi = np.nanpercentile(M_[m], [2.5, 97.5])
            row[m] = float(np.mean([rows[[r["database"] for r in rows].index(NAMES[d])][m] for d in dbs]))
            row[f"{m} 95% CI"] = f"[{lo:.2f}, {hi:.2f}]"; row[f"{m} CI width"] = float(hi - lo)
            row[f"{m} first (%)"] = float(100 * (best == k).mean())
        for a_, b_ in pairs:
            d = M_[a_] - M_[b_]; lo, hi = np.nanpercentile(d, [2.5, 97.5])
            row[f"{a_}−{b_}"] = float(row[a_] - row[b_]); row[f"{a_}−{b_} 95% CI"] = f"[{lo:+.2f}, {hi:+.2f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def fig_2(T1, out):
    import matplotlib.pyplot as plt
    style(); d = T1[(T1.metric == "F1") & T1.database.isin([NAMES[x] for x in AF_DBS])]
    fig, ax = plt.subplots(figsize=(6.5, 2.6)); x = np.arange(len(d))
    for k, (col, lab, off, mk) in enumerate([("ours", "Ours (10 Hz, TiTen beats; mean ± SD of 10 seeds)", -0.18, "o"),
                                             ("ArNetECG", "ArNetECG (raw ECG, 200 Hz)", 0.0, "s"), ("ArNet2", "ArNet2 (RR, Pan-Tompkins beats)", 0.18, "D")]):
        if col not in d or d[col].isna().all():
            continue
        ax.errorbar(x + off, d[col], yerr=d["ours_sd"] if col == "ours" else None, fmt=mk, color=COLORS[col], ms=5, lw=1, capsize=2, label=lab)
    ax.set_xticks(x, d.database); ax.set_ylabel("F1 (%)"); ax.set_title("Cross-database F1 by test database (trained on MITDB only)", loc="left")
    ax.legend(frameon=False, loc="lower left", ncol=1); ax.margins(x=0.05)
    _save(fig, out, "fig2_cross_database_f1")


# ----------------------------------------------------------------------------------------------- Table 3 (error decomposition)
def _record_oracle(p, y, rid):
    """Per record, the threshold that minimises errors (all-AF and no-AF allowed); returns decisions."""
    pred = np.zeros(len(p), bool)
    for r in np.unique(rid):
        k = np.flatnonzero(rid == r); o = k[np.argsort(p[k])]; yy = y[o]
        fn = np.r_[0, np.cumsum(yy)]                        # predict AF for o[j:] -> FN = AF among o[:j]
        fp = (~yy[::-1]).cumsum()[::-1]; fp = np.r_[fp, 0]  # FP = non-AF among o[j:]
        j = int(np.argmin(fn + fp)); pred[o[j:]] = True
    return pred


def table_3(preds, S, grid=np.linspace(0.01, 0.99, 99)):
    """Error decomposition on the raw ensemble probability, mean over seeds (F1 points):
    threshold loss = best single database-wide threshold minus 0.5; record loss = best threshold per recording (oracle)
    minus best database-wide; ranking loss = 100 minus the per-recording oracle (no threshold removes it);
    recovered = share of the record loss that the label-free valley recalibration recovers."""
    rows = []
    for db in [d for d in AF_DBS if d in preds]:
        R = preds[db]; D = R["D"]; y = D["y"] == 1; rid = D["rid"]; acc = []
        _, first = np.unique(rid, return_index=True); edges = list(np.sort(first)) + [len(y)]
        for i in range(len(R["seeds"])):
            p = R["P"][i]; f = lambda pr: 200 * (pr & y).sum() / max(2 * (pr & y).sum() + (pr & ~y).sum() + (~pr & y).sum(), 1)
            f05 = f(p > 0.5); fdb = max(f(p > t) for t in grid); frec = f(_record_oracle(p, y, rid))
            q = np.concatenate([M.recalibrate(p[a:b], S) for a, b in zip(edges[:-1], edges[1:])]); frecal = f(q > 0.5)
            fin = f(R["PRED"][i]); acc.append((fin, fdb - f05, frec - fdb, 100 - frec, 100 * (frecal - fdb) / max(frec - fdb, 1e-9)))
        a = np.mean(acc, 0)
        rows.append({"database": NAMES[db], "final F1": a[0], "threshold loss": a[1], "record loss": a[2], "ranking loss": a[3],
                     "record loss recovered by recalibration (%)": a[4]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- Table S3 (ablation)
ABLATIONS = [("Full model", {}),
             ("Recalibrate only if both peaks lie on one side of 0.5", {"recal": "one_side"}),
             ("No recalibration", {"recal": "off"}),
             ("No temporal smoothing (threshold 0.5)", {"smooth": False}),
             ("No noise override", {"noise_thresh": np.inf}),
             ("No noise tempering", {"temper": None}),
             ("Smoothing across recording boundaries", {"smooth_across": True})]


def table_s3(cfg, preds):
    """Each row changes one senior component of the same trained ensembles; F1 (AF databases) or specificity, mean over seeds."""
    rows = []
    for label, ch in ABLATIONS:
        S = dict(cfg["senior"], **ch); row = {"configuration": label}
        for db in [d for d in AF_DBS + ["nsrdb", "nstdb"] if d in preds]:
            R = preds[db]; D = R["D"]; y = D["y"] == 1; v = []
            for i in range(len(R["seeds"])):
                _, pr = M.predict_db(None, D, S, p=R["P"][i])
                c = np.array([(pr & y).sum(), (pr & ~y).sum(), (~pr & y).sum(), (~pr & ~y).sum()], float)
                v.append(_sp(c) if db in E.AF_FREE else _f1(c))
            row[NAMES[db]] = float(np.mean(v))
        row["mean F1 (AF databases)"] = float(np.mean([row[NAMES[d]] for d in AF_DBS if NAMES[d] in row]))
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- Fig S4 (ensemble size)
def ensemble_size(cfg, models, preds, sizes=(1, 2, 3, 5, 10, 20, 30, 50, 75, None)):
    """Juniors added in order of validation G-mean (weights renormalised); full senior stage; mean F1 over AF databases.
    Each junior's probabilities are computed once; an ensemble of the first k juniors is a cumulative weighted sum."""
    rows = []; dbs = [d for d in AF_DBS if d in preds]
    for s, m in models.items():
        order = np.argsort([-j["gmean"] for j in m["juniors"]]); n_all = len(order); g = np.array([m["juniors"][i]["gmean"] for i in order])
        ks = [n_all if req is None or req > n_all else req for req in sizes]; f = {k: [] for k in set(ks)}
        for db in dbs:
            D = preds[db]["D"]; y = D["y"] == 1
            cum = np.cumsum(g[:, None] * M.junior_probs(dict(juniors=[m["juniors"][i] for i in order]), D["X"]), 0)
            for k in f:
                _, pr = M.predict_db(None, D, cfg["senior"], p=cum[k - 1] / g[:k].sum())
                f[k].append(200 * (pr & y).sum() / max(2 * (pr & y).sum() + (pr & ~y).sum() + (~pr & y).sum(), 1))
            del cum
        for req, k in zip(sizes, ks):
            rows.append(dict(seed=s, size="all" if req is None else str(req), juniors=k, all_juniors=n_all, mean_f1=float(np.mean(f[k]))))
    return pd.DataFrame(rows)


def fig_s4(T, out):
    import matplotlib.pyplot as plt
    style(); g = T.groupby("size", sort=False).agg(juniors=("juniors", "mean"), mean=("mean_f1", "mean"), std=("mean_f1", "std")).reset_index()
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for s, d in T.groupby("seed"):
        ax.plot(d.juniors, d.mean_f1, color="#bbbbbb", lw=0.6, zorder=1)
    ax.errorbar(g.juniors, g["mean"], yerr=g["std"], fmt="o-", color=COLORS["ours"], ms=3.5, lw=1.2, capsize=2, zorder=2, label="mean ± SD of 10 seeds")
    ax.set_xscale("log"); ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"]); ax.set_xlabel("juniors in the ensemble")
    ax.set_ylabel("mean F1 over AF databases (%)"); ax.set_title("Most of the performance comes from the first juniors", loc="left")
    ax.legend(frameon=False, loc="lower right"); _save(fig, out, "figS4_ensemble_size")


# ----------------------------------------------------------------------------------------------- Fig S3 (NSTDB)
def nstdb_table(preds):
    """Whole-record and noise-block specificity per SNR (NSTDB noise: 2 min on / 2 min off from minute 5), mean +- SD over seeds."""
    R = preds["nstdb"]; D = R["D"]; mid = (D["t0"] + D["t1"]) / 2; noisy = (mid >= 300) & (((mid - 300) // 120) % 2 == 0)
    snr = np.array([int(str(n)[4:].replace("_", "-")) for n in D["names"]])[D["rid"]]; rows = []
    for i, s in enumerate(R["seeds"]):
        for seg, m in [("whole record", np.ones(len(mid), bool)), ("noise blocks", noisy)]:
            for v in sorted(set(snr), reverse=True):
                k = m & (snr == v); rows.append(dict(seed=s, segment=seg, snr_db=v, windows=int(k.sum()), spec=100 * (1 - R["PRED"][i][k].mean())))
    return pd.DataFrame(rows)


def fig_s3(T, out):
    import matplotlib.pyplot as plt
    style(); fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for seg, col, mk in [("whole record", COLORS["ours"], "o"), ("noise blocks", "#8c564b", "s")]:
        g = T[T.segment == seg].groupby("snr_db").spec.agg(["mean", "std"]).reset_index()
        ax.errorbar(g.snr_db, g["mean"], yerr=g["std"], fmt=mk + "-", color=col, ms=3.5, lw=1.2, capsize=2, label=seg)
    ax.set_xlabel("signal-to-noise ratio (dB)"); ax.set_ylabel("specificity (%)"); ax.invert_xaxis()
    ax.set_title("NSTDB: specificity holds to +12 dB", loc="left"); ax.legend(frameon=False, loc="lower left"); _save(fig, out, "figS3_nstdb_snr")


# ----------------------------------------------------------------------------------------------- Fig S5, S6
def fig_s5(preds, out):
    """Cumulative share of false positives, false negatives and all errors against recordings sorted by their errors."""
    import matplotlib.pyplot as plt
    style(); dbs = [d for d in AF_DBS if d in preds]; fig, axs = plt.subplots(1, len(dbs), figsize=(1.3 * len(dbs), 2.0), sharey=True)
    rows = []
    for ax, db in zip(np.atleast_1d(axs), dbs):
        c, _ = our_counts(preds[db]); err = c.fp + c.fn; o = np.argsort(-err.values); x = np.arange(1, len(o) + 1)
        for col, lab, colr in [("fp", "false positives", "#c2185b"), ("fn", "false negatives", "#ff7f0e")]:
            v = c[col].values[o]; ax.plot(x, 100 * np.cumsum(v) / max(v.sum(), 1e-9), color=colr, lw=1, label=lab)
        v = err.values[o]; cs = 100 * np.cumsum(v) / max(v.sum(), 1e-9); ax.plot(x, cs, color="k", lw=1.2, label="all errors")
        half = int(np.searchsorted(cs, 50) + 1); rows.append(dict(database=NAMES[db], recordings=len(o), recordings_with_half_of_errors=half))
        ax.set_title(f"{NAMES[db]}\n{half} of {len(o)} hold half", fontsize=7); ax.set_xlabel("recordings")
    np.atleast_1d(axs)[0].set_ylabel("cumulative share (%)"); np.atleast_1d(axs)[0].legend(frameon=False, fontsize=6, loc="lower right")
    _save(fig, out, "figS5_error_concentration")
    return pd.DataFrame(rows)


def feature_contributions(models, preds):
    """Mean |contribution to the ensemble logit| per feature over all test windows, mean over seeds."""
    names = sig.FEATS[:20]; acc = []
    X = np.concatenate([preds[d]["D"]["X"] for d in AF_DBS + ["nsrdb"] if d in preds])
    for m in models.values():
        C = np.zeros(20)
        for j, w in zip(m["juniors"], m["w"]):
            t = ((X[:, j["feat"]] - j["mu"]) / j["sigma"]) * j["coef"]; C[j["feat"]] += w * np.abs(t).mean(0)
        acc.append(C)
    a = np.array(acc); return pd.DataFrame(dict(feature=names, mean_abs_logit=a.mean(0), sd=a.std(0, ddof=1) if len(a) > 1 else 0)).sort_values("mean_abs_logit", ascending=False)


def fig_s6(T, out):
    import matplotlib.pyplot as plt
    style(); d = T.iloc[::-1]; fig, ax = plt.subplots(figsize=(3.4, 3.4))
    ax.barh(d.feature, d.mean_abs_logit, xerr=d.sd, color=COLORS["ours"], height=0.7, error_kw=dict(lw=0.6))
    ax.set_xlabel("mean |contribution to the ensemble logit|"); ax.set_title("Feature contributions (test windows)", loc="left")
    _save(fig, out, "figS6_feature_contributions")


# ----------------------------------------------------------------------------------------------- Table S4 (burden)
def table_s4(cfg, preds):
    """Absolute AF-burden error per recording (IRIDIA-AF: per patient) in percentage points, each model on its own windows:
    burden = share of labelled windows called AF, reference = share labelled AF. Median (IQR); paired Wilcoxon signed-rank
    test of ours against each model; wins / ties / losses = ours closer by more than 0.5 points / within 0.5 / farther."""
    from scipy.stats import wilcoxon
    sets = {NAMES[d]: [d] for d in AF_DBS if d in preds}
    sets["Developer-independent databases"] = [d for d in AF_DBS if d in preds and d not in DEV_TIED]
    err = {}
    for db in [d for d in AF_DBS if d in preds]:
        g = E.groups(cfg, db); R = preds[db]; D = R["D"]; y = D["y"] == 1
        unit = np.array([g.get(n, n) for n in D["names"]])[D["rid"]] if db == "iridia" else D["names"][D["rid"]]
        pr = R["PRED"].mean(0)                              # mean over seeds of the AF call
        ours = pd.DataFrame(dict(u=unit, p=pr, y=y)).groupby("u").mean()
        e = {"ours": (100 * (ours.p - ours.y)).abs()}
        T = load_competitors(cfg, db)
        for mname in COMP:
            if T is None or not (T.model == mname).any():
                continue
            d = T[T.model == mname]; gg = g if db == "iridia" else {}
            u = d.record.map(lambda r: gg.get(r, r)); b = pd.DataFrame(dict(u=u, p=d.pred == 1, y=d.label == 1)).groupby("u").mean()
            e[mname] = (100 * (b.p - b.y)).abs()
        err[db] = pd.DataFrame(e)
    rows = []
    for label, dbs in sets.items():
        Z = pd.concat([err[d].assign(db=d) for d in dbs]); row = {"set": label, "units": len(Z), "ours": _miqr(Z.ours)}
        for mname in COMP:
            if mname not in Z or Z[mname].isna().all():
                continue
            z = Z.dropna(subset=["ours", mname]); dlt = z[mname] - z.ours
            p = wilcoxon(z.ours, z[mname]).pvalue if (dlt != 0).any() else 1.0
            row[mname] = _miqr(z[mname]); row[f"p vs {mname}"] = f"{p:.2g}"
            row[f"W/T/L vs {mname}"] = f"{int((dlt > 0.5).sum())} / {int((dlt.abs() <= 0.5).sum())} / {int((dlt < -0.5).sum())}"
        rows.append(row)
    return pd.DataFrame(rows)


def _miqr(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return f"{np.median(v):.2f} ({np.percentile(v, 25):.2f}–{np.percentile(v, 75):.2f})" if len(v) else "—"


# ----------------------------------------------------------------------------------------------- Table 2 (Lithuania, 30 s grid)
def _epoch_calls(t0, t1, pred, n_ep, ep=30.0):
    """Share of each 30 s epoch covered by AF windows; called AF if more than half."""
    return _epoch_cover(np.ascontiguousarray(t0[pred], np.float64), np.ascontiguousarray(t1[pred], np.float64), int(n_ep), float(ep)) > 0.5 * ep


try:
    from numba import njit as _njit
except ImportError:
    _njit = lambda **k: (lambda f: f)


@_njit(cache=True)
def _epoch_cover(t0, t1, n_ep, ep):
    cover = np.zeros(n_ep)
    for w in range(len(t0)):
        a = t0[w]; b = t1[w]; i0 = int(a // ep); i1 = int(min(b, n_ep * ep - 1e-9) // ep)
        for k in range(i0, min(i1, n_ep - 1) + 1):
            cover[k] += max(0.0, min(b, (k + 1) * ep) - max(a, k * ep))
    return cover


def table_2(cfg, preds):
    """Lithuanian cohort on one grid of 30 s epochs: an epoch is AF if more than half of its reference beats are AF; a model
    calls it AF if its AF windows cover more than half of it. Ours: majority over seeds. 95% CI resamples patients;
    burden MAE = mean absolute AF-burden error per patient (percentage points)."""
    if "lithuania" not in preds:
        return None
    st = os.path.join(cfg["paths"]["store"], "lithuania"); R = preds["lithuania"]; D = R["D"]; T = load_competitors(cfg, "lithuania")
    maj = R["PRED"].mean(0) >= 0.5; per = {k: [] for k in ["ours"] + COMP}
    for i, n in enumerate(D["names"]):
        a = np.load(os.path.join(st, n + ".ann.npz")); fs = float(a["fs"]); rb = a["ref_beats"] / fs; raf = a["ref_af"].astype(bool)
        n_ep = int(np.ceil(rb.max() / 30.0)) if len(rb) else 0
        e = np.minimum((rb // 30).astype(int), n_ep - 1); cnt = np.bincount(e, minlength=n_ep); afc = np.bincount(e, weights=raf, minlength=n_ep)
        lab = cnt > 0; y = afc > 0.5 * np.maximum(cnt, 1)
        k = D["rid"] == i
        calls = {"ours": _epoch_calls(D["t0"][k], D["t1"][k], maj[k], n_ep)}
        if T is not None:
            for mname in COMP:
                d = T[(T.model == mname) & (T.record == n)]
                if len(d):
                    calls[mname] = _epoch_calls(d.t_start.values, d.t_end.values, d.pred.values == 1, n_ep)
        for mname, c in calls.items():
            c = c[lab]; yy = y[lab]
            per[mname].append([(c & yy).sum(), (c & ~yy).sum(), (~c & yy).sum(), (~c & ~yy).sum(), 100 * abs(c.mean() - yy.mean())])
    rows = []
    for mname, v in per.items():
        if not v:
            continue
        v = np.array(v, float); c = v[:, :4]; idx = E.draws(cfg, len(v)); bs = _f1(c[idx].sum(1))
        tp, fp, fn, tn = c.sum(0)
        rows.append({"model": mname, "patients": len(v), "F1": float(_f1(c.sum(0))), "95% CI": f"{np.percentile(bs, 2.5):.1f}–{np.percentile(bs, 97.5):.1f}",
                     "Se": 100 * tp / (tp + fn), "Sp": 100 * tn / (tn + fp), "PPV": 100 * tp / max(tp + fp, 1), "burden MAE (pp)": v[:, 4].mean(),
                     "epochs": int(c.sum())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- Table S9
def _project(t0, t1, c0, c1, cp):
    """Time-weighted share of AF calls of the windows (c0, c1, cp) that overlap each window [t0, t1], and the covered share."""
    o = np.argsort(c0); c0, c1, cp = c0[o], c1[o], cp[o]
    share = np.full(len(t0), np.nan); cover = np.zeros(len(t0))
    lo = np.searchsorted(c1, t0, side="right"); hi = np.searchsorted(c0, t1, side="left")
    for i in range(len(t0)):
        a, b = lo[i], hi[i]
        if b <= a:
            continue
        ov = np.clip(np.minimum(c1[a:b], t1[i]) - np.maximum(c0[a:b], t0[i]), 0, None); s = ov.sum()
        if s > 0:
            share[i] = (ov * cp[a:b]).sum() / s; cover[i] = s / (t1[i] - t0[i])
    return share, cover


HG_INDEP = ["afdb", "ltaf", "sph", "sphdb", "iridia"]   # developer-independent databases; Lithuania reported separately (ArNet2 depends on its beat source there)


def table_s9(cfg, preds):
    """Home-ground index. Both networks are mapped onto our windows (time-weighted majority of their calls, at least half of
    the window covered); ours is the majority over seeds. A = both networks agree and are right while ours is wrong;
    D = both agree and are wrong while ours is right. Index = A/(A+D): when both networks dispute our call, how often the
    reference sides with them. 'Interior' leaves out windows next to an AF/non-AF label change. 95% CIs resample patients
    (records where no patient identifier exists). Last rows: SHDB-AF minus the pooled index of the developer-independent
    databases (AFDB, LTAFDB, SPH, SPHDB, IRIDIA-AF; then with Lithuania), each database resampled separately; two-sided
    bootstrap p."""
    per = {}; n_boot = cfg["eval"]["n_boot"]
    for db in [d for d in AF_DBS if d in preds]:
        R = preds[db]; D = R["D"]; T = load_competitors(cfg, db)
        if T is None or not all((T.model == m).any() for m in HOME_NETS):
            continue
        names = np.asarray(D["names"]); rid = D["rid"]; t0 = D["t0"]; t1 = D["t1"]; y = D["y"] == 1
        ours = R["PRED"].mean(0) > 0.5; call = {}; ok = np.ones(len(y), bool)
        for m in HOME_NETS:
            sh = np.full(len(y), np.nan); cv = np.zeros(len(y)); Tm = T[T.model == m]
            for r, g in Tm.groupby("record"):
                k = np.where(names[rid] == r)[0]
                if len(k):
                    sh[k], cv[k] = _project(t0[k], t1[k], g.t_start.values.astype(float), g.t_end.values.astype(float), (g.pred.values == 1).astype(float))
            ok &= ~np.isnan(sh) & (cv >= 0.5); call[m] = sh > 0.5
        agree = call[HOME_NETS[0]] == call[HOME_NETS[1]]
        A = ok & (ours != y) & agree & (call[HOME_NETS[0]] == y); Dw = ok & (ours == y) & agree & (call[HOME_NETS[0]] != y)
        edge = np.zeros(len(y), bool)
        for i in range(len(names)):
            k = np.where(rid == i)[0]; k = k[np.argsort(t0[k])]; yy = y[k]; e = np.zeros(len(k), bool)
            e[1:] |= yy[1:] != yy[:-1]; e[:-1] |= yy[:-1] != yy[1:]; edge[k] = e
        g = E.groups(cfg, db); units = np.array([g.get(n, n) for n in names]); uu, inv = np.unique(units, return_inverse=True)
        c = np.zeros((len(uu), 4)); w = inv[rid]
        for j, v in enumerate([A, Dw, A & ~edge, Dw & ~edge]):
            np.add.at(c[:, j], w[v], 1)
        per[db] = c

    def idx(c, j=0):
        return c[..., j] / np.maximum(c[..., j] + c[..., j + 1], 1)

    rows = []
    for db, c in per.items():
        cb = c[E.draws(cfg, len(c))].sum(1); bs = idx(cb); bi = idx(cb, 2)
        s = c.sum(0)
        rows.append({"database": NAMES[db], "units": len(c), "A": int(s[0]), "D": int(s[1]), "index": float(idx(s)),
                     "95% CI": f"[{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]",
                     "A interior": int(s[2]), "D interior": int(s[3]), "index interior": float(idx(s, 2)),
                     "95% CI interior": f"[{np.percentile(bi, 2.5):.2f}, {np.percentile(bi, 97.5):.2f}]"})
    if "shdb" in per:
        for label, ind in [("SHDB-AF minus AFDB, LTAFDB, SPH, SPHDB, IRIDIA-AF", HG_INDEP), ("SHDB-AF minus the same with Lithuania", HG_INDEP + ["lithuania"])]:
            ind = [d for d in ind if d in per]
            if not ind:
                continue
            row = {"database": label}
            for j, sfx in [(0, ""), (2, " interior")]:
                H = per["shdb"]; hb = idx(H[E.draws(cfg, len(H))].sum(1), j)
                pool = sum(per[d][E.draws(cfg, len(per[d]))].sum(1) for d in ind); pb = idx(pool, j)
                dd = hb - pb; obs = float(idx(H.sum(0), j) - idx(sum(per[d].sum(0) for d in ind), j))
                row["index" + sfx] = obs; row["95% CI" + sfx] = f"[{np.percentile(dd, 2.5):+.2f}, {np.percentile(dd, 97.5):+.2f}]"
                row["p" + sfx] = float(max(2 * min((dd <= 0).mean(), (dd >= 0).mean()), 1 / n_boot))
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- CinC 2017
def table_cinc(cfg, preds):
    """Recordings that hold at least one full 64-beat window (the paper model's unit); a recording is AF if any window is
    called AF; AUC from the mean window probability. ArNet models on the same recordings, every window fed as a
    duplicated pair (they return a constant for a lone window). Noise class counts as non-AF."""
    from sklearn.metrics import roc_auc_score
    if "cinc2017" not in preds:
        return None
    R = preds["cinc2017"]; D = R["D"]; st = os.path.join(cfg["paths"]["store"], "cinc2017"); fs = float(cfg["databases"]["cinc2017"].get("fs", 300))
    has = np.unique(D["rid"]); long = np.array([data.n_samples(st, D["names"][r]) >= 30 * fs for r in has])
    keep = has[long]; names = D["names"][keep]; lab = E.groups(cfg, "cinc2017"); y = np.array([lab.get(n, "?") == "A" for n in names])
    rows = []
    def add(lab, call, prob, extra={}):
        tp, fp, fn, tn = (call & y).sum(), (call & ~y).sum(), (~call & y).sum(), (~call & ~y).sum()
        rows.append(dict(model=lab, recordings=len(y), af=int(y.sum()), AUC=roc_auc_score(y, prob), Se=100 * tp / (tp + fn), Sp=100 * tn / (tn + fp),
                         PPV=100 * tp / max(tp + fp, 1), F1=200 * tp / (2 * tp + fp + fn), **extra))
    f1s = []
    for i in range(len(R["seeds"])):
        n_all = len(D["names"]); cnt = np.bincount(D["rid"], minlength=n_all)
        call = (np.bincount(D["rid"], R["PRED"][i].astype(float), minlength=n_all) > 0)[keep]
        prob = (np.bincount(D["rid"], R["P"][i], minlength=n_all)[keep] / cnt[keep]); f1s.append((call, prob))
    call = np.mean([c for c, _ in f1s], 0) >= 0.5; prob = np.mean([p for _, p in f1s], 0)
    per_seed_f1 = [200 * (c & y).sum() / (2 * (c & y).sum() + (c & ~y).sum() + (~c & y).sum()) for c, _ in f1s]
    add("ours (paper model, majority over seeds)", call, prob, {"F1 mean ± SD over seeds": f"{np.mean(per_seed_f1):.2f} ± {np.std(per_seed_f1, ddof=1):.2f}"})
    T = load_competitors(cfg, "cinc2017")
    if T is not None:
        for mname in COMP:
            d = T[T.model == mname]; g = d.groupby("record")
            c = g.pred.max().reindex(names).fillna(0).values.astype(bool); p = g.proba.mean().reindex(names).fillna(0).values
            add(f"{mname} (duplicated windows)" if mname in DUPLICATED else mname, c, p, {"coverage (%)": 100 * float(pd.Index(names).isin(d.record).mean())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- Fig 4 / Table S6 (benchmark dependence)
def _parse_ci(s):
    import re
    v = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", str(s))]
    return v if len(v) == 2 else [np.nan, np.nan]


def benchmark_subsets(T1):
    """Every non-empty subset of the AF databases on which all three models were scored: the equal-weight mean F1 of
    each model, the winner (highest mean) and its margin over the runner-up."""
    import itertools
    t = T1[T1.metric == "F1"]; t = t[t.database.isin([NAMES[d] for d in AF_DBS])].set_index("database")[["ours"] + COMP].dropna()
    rows = []
    for k in range(1, len(t) + 1):
        for S in itertools.combinations(t.index, k):
            m = t.loc[list(S)].mean(); w = m.idxmax()
            rows.append(dict(k=k, databases=" + ".join(S), winner=w, margin=m.max() - m.drop(w).max(), **m.to_dict()))
    return pd.DataFrame(rows)


def fig_4(T1, sub, out):
    import matplotlib.pyplot as plt
    style()
    t = T1[(T1.metric == "F1") & T1.database.isin([NAMES[d] for d in AF_DBS])].reset_index(drop=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.42))
    y = np.arange(len(t))[::-1]
    offs = [0.15, -0.15] if len(COMP) == 2 else list(np.linspace(0.3, -0.3, len(COMP)))
    for comp, off in zip(COMP, offs):
        if f"ours−{comp}" not in t:
            continue
        d = t[f"ours−{comp}"].values.astype(float); ci = np.array([_parse_ci(s) for s in t[f"ours−{comp} 95% CI"]])
        a.errorbar(d, y + off, xerr=[d - ci[:, 0], ci[:, 1] - d], fmt="o", ms=4, color=COLORS[comp], lw=1, capsize=2, label=f"ours − {LABELS.get(comp, comp)}")
    a.axvline(0, color="0.5", lw=0.8, ls="--"); a.set_yticks(y, t.database); a.set_xlabel("F1 difference, ours − network (points)")
    a.set_title("Per-database differences go both ways", loc="left"); a.margins(y=0.06)
    if len(COMP) == 2:
        a.legend(frameon=False, loc="upper right")
    else:                                                # more networks: legend below the panel, clear of the data
        a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    win = sub.groupby("k").winner.value_counts(normalize=True).unstack(fill_value=0) * 100; cnt = sub.groupby("k").size()
    bottom = np.zeros(len(win))
    for m, lab in [("ours", "ours (10 Hz)")] + [(c, LABELS.get(c, c)) for c in COMP]:
        v = win[m].values if m in win else np.zeros(len(win)); b.bar(win.index, v, bottom=bottom, color=COLORS[m], width=0.75, label=lab); bottom += v
    b.set_xticks(win.index, [f"{k}\n({cnt[k]})" for k in win.index]); b.set_xlabel("Test databases in the benchmark (number of subsets)")
    b.set_ylabel("Subsets won by mean F1 (%)"); b.set_ylim(0, 100); b.set_title("Which model wins depends on the databases chosen", loc="left")
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    for ax, L in ((a, "A"), (b, "B")):
        ax.text(-0.14, 1.06, L, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    _save(fig, out, "fig4_benchmark_dependence")


# ----------------------------------------------------------------------------------------------- Fig 5 (patient-level disagreement)
def record_errors(cfg, preds, comp="ArNetECG"):
    """Per recording: share of labelled windows wrong for ours (mean over seeds) and the network, plus raw counts."""
    rows = []
    for db in [d for d in AF_DBS if d in preds]:
        T = load_competitors(cfg, db)
        if T is None or not (T.model == comp).any():
            continue
        o, _ = our_counts(preds[db]); c = comp_counts(T, comp)
        for r in o.index.intersection(c.index):
            a, b = o.loc[r], c.loc[r]
            rows.append(dict(db=NAMES[db], record=r, n_ours=a.sum(), n_comp=b.sum(), err_ours=(a.fp + a.fn) / a.sum(), err_comp=(b.fp + b.fn) / b.sum(),
                             **{f"ours_{k}": a[k] for k in ["tp", "fp", "fn", "tn"]}, **{f"comp_{k}": b[k] for k in ["tp", "fp", "fn", "tn"]}))
    return pd.DataFrame(rows)


def fragility(er, kmax=6):
    """F1 difference ours − network per database as recordings are removed one at a time, each time the recording whose
    removal brings the difference closest to zero (greedy)."""
    rows = []
    for db, g in er.groupby("db", sort=False):
        g = g.set_index("record"); keep = list(g.index)
        def dlt(rs):
            s = g.loc[rs].sum()
            return (200 * s.ours_tp / max(2 * s.ours_tp + s.ours_fp + s.ours_fn, 1e-12)) - (200 * s.comp_tp / max(2 * s.comp_tp + s.comp_fp + s.comp_fn, 1e-12))
        rows.append(dict(db=db, k=0, diff=dlt(keep), removed=""))
        for k in range(1, kmax + 1):
            if len(keep) <= 2:
                break
            best = min(keep, key=lambda r: abs(dlt([x for x in keep if x != r]))); keep.remove(best)
            rows.append(dict(db=db, k=k, diff=dlt(keep), removed=best))
    return pd.DataFrame(rows)


DB_COLORS = dict(zip([NAMES[d] for d in AF_DBS], ["#4c72b0", "#55a868", "#c44e52", "#8172b2", "#ccb974", "#64b5cd", "#8c613c"]))


def fig_5(er, fr, out):
    import matplotlib.pyplot as plt
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(wspace=0.38))
    sq = lambda v: np.sqrt(100 * np.asarray(v))
    for db, g in er.groupby("db", sort=False):
        a.scatter(sq(g.err_comp), sq(g.err_ours), s=10, color=DB_COLORS.get(db, "0.5"), alpha=.75, lw=0, label=db)
    lim = sq(1.0); a.plot([0, lim], [0, lim], color="0.5", lw=.8, ls="--"); tk = [0, 1, 5, 10, 25, 50, 100]
    a.set_xticks(np.sqrt(tk), tk); a.set_yticks(np.sqrt(tk), tk); a.set_xlim(-.3, lim + .3); a.set_ylim(-.3, lim + .3); a.set_aspect("equal")
    a.set_xlabel("ArNetECG: windows wrong per recording (%)"); a.set_ylabel("Ours: windows wrong per recording (%)")
    a.set_title("The models fail on different patients", loc="left")
    a.text(lim * .97, lim * .08, "ours better", ha="right", fontsize=7, color="0.35"); a.text(lim * .05, lim * .92, "ArNetECG better", fontsize=7, color="0.35")
    a.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, handletextpad=0.1, columnspacing=0.8, markerscale=1.3)
    end = {}
    for db, g in fr.groupby("db", sort=False):
        b.plot(g.k, g["diff"], "o-", ms=3, lw=1.2, color=DB_COLORS.get(db, "0.5")); end[db] = (g.k.iloc[-1], g["diff"].iloc[-1])
    near = [d for d, (_, v) in end.items() if abs(v) < 0.5]
    for d, (x, v) in end.items():
        if d not in near:
            b.text(x + 0.15, v, d, fontsize=6, va="center", color=DB_COLORS.get(d, "0.3"))
    if near:
        b.text(max(x for x, _ in end.values()) + 0.15, 0.55, ",\n".join([", ".join(near[i:i + 2]) for i in range(0, len(near), 2)]), fontsize=6, va="bottom", color="0.3")
    b.axhline(0, color="0.5", lw=.8, ls="--"); b.set_xlim(-0.3, fr.k.max() + 1.8); b.set_xticks(range(int(fr.k.max()) + 1))
    b.set_xlabel("Recordings removed (those that most close the gap)"); b.set_ylabel("F1 difference, ours − ArNetECG (points)")
    b.set_title("Most database-level gaps rest on a few patients", loc="left")
    for ax, L in ((a, "A"), (b, "B")):
        ax.text(-0.16, 1.04, L, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    _save(fig, out, "fig5_patient_disagreement")


def record_outcomes(er, margin=0.05, both=0.20):
    """Per network: recordings on which ours makes at least `margin` fewer window errors, on which the two are within
    `margin`, on which the network makes at least `margin` fewer, and on which both get more than `both` of windows wrong."""
    d = er.err_ours - er.err_comp
    return dict(ours=int((d <= -margin).sum()), tie=int(((d > -margin) & (d < margin)).sum()), comp=int((d >= margin).sum()),
                both=int(((er.err_ours > both) & (er.err_comp > both)).sum()), n=len(er))


def fig_5_multi(ers, frs, out):
    """Fig 5 with more than two networks. Top: for each network, the recordings on which ours is at least 5 percentage
    points better (share of windows wrong), within 5 points, or the network is at least 5 points better. Bottom: F1
    difference ours − network per database as recordings are removed (fragility)."""
    fig_5_draw({c: record_outcomes(e) for c, e in ers.items()}, frs, out)


def fig_5_draw(outs, frs, out):
    """Draw Fig 5 from the per-network recording outcomes (record_outcomes) and the fragility curves."""
    import matplotlib.pyplot as plt
    style()
    comps = list(outs); n = len(comps)
    fig = plt.figure(figsize=(7.4, 4.6)); gs = fig.add_gridspec(2, n, hspace=0.75, wspace=0.42, height_ratios=[0.62, 1])
    a = fig.add_subplot(gs[0, :]); y = np.arange(n)[::-1]; tot = max(o["n"] for o in outs.values())
    seg = [("ours", "minimal detector ≥ 5 points better", COLORS["ours"], "white"), ("tie", "within 5 points", "#d9d9d9", "black"),
           ("comp", "network ≥ 5 points better", "#c0392b", "white")]
    for yy, comp in zip(y, comps):
        o = outs[comp]; left = 0
        for k, lab, col, tc in seg:
            a.barh(yy, o[k], left=left, color=col, height=0.62, label=lab if yy == y[0] else None, edgecolor="white", lw=0.6)
            a.text(left + o[k] / 2, yy, str(o[k]), ha="center", va="center", fontsize=7, color=tc); left += o[k]
        a.text(tot * 1.01, yy, f"both > 20% wrong: {o['both']}", va="center", fontsize=6.5, color="0.3")
    a.set_yticks(y, [f"vs {LABELS.get(c, c)}" for c in comps]); a.set_xlim(0, tot); a.set_xlabel(f"Recordings (of {tot}), by difference in share of windows wrong")
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1.2, columnspacing=1.2)
    a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
    for j, comp in enumerate(comps):
        lab = LABELS.get(comp, comp); b = fig.add_subplot(gs[1, j]); fr = frs[comp]
        for db, g in fr.groupby("db", sort=False):
            b.plot(g.k, g["diff"], "o-", ms=2, lw=1, color=DB_COLORS.get(db, "0.5"), label=db)
        b.axhline(0, color="0.5", lw=.8, ls="--"); b.set_xticks(range(0, int(fr.k.max()) + 1, 2)); b.set_xlabel("Recordings removed")
        b.set_title(f"ours − {lab}", loc="left")
        if j == 0:
            b.set_ylabel("F1 difference (points)"); h, l = b.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.03), handletextpad=0.3, columnspacing=1.0)
    fig.text(0.05, 0.955, "A", fontweight="bold", fontsize=10); fig.text(0.05, 0.50, "B", fontweight="bold", fontsize=10)
    fig.text(0.09, 0.955, "On most recordings the two models are within 5 points; each model wins some", fontsize=8)
    fig.text(0.09, 0.50, "Most database-level gaps rest on a few recordings (those that most close the gap removed first)", fontsize=8)
    _save(fig, out, "fig5_patient_disagreement")


# ----------------------------------------------------------------------------------------------- Fig 6 (opposite verdicts)
def pick_opposite(er, min_windows=300):
    """Two recordings in each direction: the largest difference in error share, from two different databases."""
    e = er[er.n_ours >= min_windows].assign(d=lambda z: z.err_ours - z.err_comp); out = []
    for sign in (-1, 1):
        s = e[np.sign(e.d) == sign].reindex(e.d.abs().sort_values(ascending=False).index).dropna(subset=["d"]); seen = set()
        for _, r in s.iterrows():
            if r.db not in seen:
                out.append((r.db, r.record)); seen.add(r.db)
            if len(seen) == 2:
                break
    return out


def fig_6(cfg, preds, picks, out, comp="ArNetECG"):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    style(); inv = {v: k for k, v in NAMES.items()}
    fig, axs = plt.subplots(len(picks), 1, figsize=(7.2, 1.75 * len(picks)), gridspec_kw=dict(hspace=0.75)); rows = []
    for ax, (dbn, rid), L in zip(np.atleast_1d(axs), picks, "ABCDEFGH"):
        db = inv[dbn]; R = preds[db]; D = R["D"]; m = D["names"][D["rid"]] == rid
        t0 = D["t0"][m] / 3600; t1 = D["t1"][m] / 3600; y = D["y"][m] == 1; p = R["P"][:, m].mean(0); dec = R["PRED"][:, m].mean(0) >= .5
        T = load_competitors(cfg, db); c = T[(T.record == rid) & (T.model == comp)]
        for a_, b_, yy in zip(t0, t1, y):
            if yy:
                ax.axvspan(a_, b_, color="#f2c4c4", lw=0)
        ax.step(c.t_start / 3600, c.proba, where="post", color=COLORS[comp], lw=.6, label=f"{comp} P(AF)")
        ax.step(t0, p, where="post", color=COLORS["ours"], lw=.6, label="ours P(AF), mean of seeds")
        eo = 100 * np.mean(dec != y); ee = 100 * np.mean((c.pred == 1).values != (c.label == 1).values)
        ax.set_ylim(-0.05, 1.05); ax.set_yticks([0, .5, 1]); ax.set_xlim(0, max(t1.max(), (c.t_end / 3600).max())); ax.set_ylabel("P(AF)")
        ax.set_title(f"{dbn} {rid.replace('record_', '')}: ours wrong in {eo:.0f}% of windows, {comp} in {ee:.0f}%", loc="left")
        ax.text(-0.1, 1.08, L, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
        rows.append(dict(panel=L, database=dbn, record=rid, hours=float(t1.max()), reference_af_pct=100 * float(y.mean()), ours_wrong_pct=eo, comp_wrong_pct=ee))
    ax = np.atleast_1d(axs); ax[-1].set_xlabel("Time (h)"); h, l = ax[0].get_legend_handles_labels()
    ax[0].legend(h + [Patch(color="#f2c4c4")], l + ["reference AF"], frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.25))
    _save(fig, out, "fig6_opposite_verdicts")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- Fig 7 / Table 4 (human review)
def table_review(rv):
    """Mean over seeds and draws (and over databases for the 'mean' column) of F1 after simulated review; strips are
    reviewer-confirmed windows; F1 over every labelled window (confirmed strips included)."""
    g = rv.groupby(["setting", "db"]).f1.mean().unstack()
    g = g.rename(columns=NAMES); g["mean (7 AF databases)"] = g.mean(1)
    st = rv.groupby("setting").agg(strips_per_db=("strips", "mean"), reviewed_share=("reviewed", "sum")).reset_index()
    tot = rv.groupby("setting").recordings.sum().values
    st["reviewed recordings (%)"] = 100 * st.reviewed_share / tot; order = list(dict.fromkeys(rv.setting))
    return g.reindex(order).reset_index().merge(st[["setting", "reviewed recordings (%)"]], on="setting")


def table_review_flagged(rv, db="lithuania"):
    """Flagged positives on one cohort: F1, burden MAE, AF patients found and non-AF patients cleared (burden >= 4% = AF)."""
    d = rv[(rv.db == db) & rv.setting.isin(["automatic", "flagged, k=10 bands", "flagged, k=10 bands, 90% reviewer", "oracle threshold per recording"])]
    g = d.groupby("setting", sort=False).agg(F1=("f1", "mean"), F1_min=("f1", "min"), F1_max=("f1", "max"), burden_mae=("burden_mae", "mean"),
                                             af_found=("af_found", "mean"), af=("af", "first"), nonaf_cleared=("nonaf_cleared", "mean"), nonaf=("nonaf", "first"),
                                             reviewed=("reviewed", "mean"))
    return g.reset_index()


def fig_7(rv, out):
    import matplotlib.pyplot as plt
    style(); m = rv.groupby(["setting", "db"]).f1.mean().unstack().mean(1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.35)); ks = [0, 1, 3, 5, 10, 20]
    for how, lab, col in [("random", "random strips", COLORS["ours"]), ("uncertain", "most uncertain strips", "0.6")]:
        v = [m["automatic"]] + [m[f"{how} k={k}"] for k in ks[1:]]
        a.plot(ks, v, "o-", color=col, lw=1.4, ms=3.5, label=lab)
    a.axhline(m["oracle threshold per recording"], color="0.4", ls=":", lw=1); a.text(20, m["oracle threshold per recording"], "best threshold per recording", fontsize=6, ha="right", va="bottom", color="0.3")
    a.set_xlabel("Strips confirmed per recording"); a.set_ylabel("Mean F1, 7 AF databases (%)"); a.legend(frameon=False, loc="lower right")
    a.set_title("Random strips beat uncertain ones", loc="left")
    qs = [0, 10, 20, 30, 50, 100]
    for pol, lab, col in [("least confident", "least confident first", COLORS["ours"]), ("random recordings", "random recordings", "0.6")]:
        v = [m["automatic"]] + [m[f"{pol} {q}%, k=5"] for q in qs[1:-1]] + [m["random k=5"]]
        b.plot(qs, v, "o-", color=col, lw=1.4, ms=3.5, label=lab)
    b.set_xlabel("Recordings reviewed (%), 5 strips each"); b.set_ylabel("Mean F1, 7 AF databases (%)"); b.legend(frameon=False, loc="lower right")
    b.set_title("Least confident recordings first", loc="left")
    for ax, L in ((a, "A"), (b, "B")):
        ax.text(-0.15, 1.05, L, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    _save(fig, out, "fig7_human_review")


# ----------------------------------------------------------------------------------------------- Table 5 (training data)
def table_datasize(ds, preds):
    """Leave-one-database-out retraining (datasize.py): F1 on each held-out AF database and NSRDB specificity, mean over
    seeds, against the paper model (MITDB only) on the same seeds."""
    seeds = sorted(ds.seed.unique()); rows = []
    ref = {}
    for db in AF_DBS + ["nsrdb"]:
        if db in preds:
            R = preds[db]; i = [k for k, s in enumerate(R["seeds"]) if s in seeds]; y = R["D"]["y"] == 1
            v = []
            for k in i:
                pr = R["PRED"][k]; tp, fp, fn, tn = (pr & y).sum(), (pr & ~y).sum(), (~pr & y).sum(), (~pr & ~y).sum()
                v.append(100 * tn / max(tn + fp, 1) if db == "nsrdb" else 200 * tp / max(2 * tp + fp + fn, 1))
            ref[db] = float(np.mean(v))
    row = {"training set": "MITDB only (paper model, 24 h, 48 recordings)"}; row.update({NAMES[d]: ref.get(d) for d in AF_DBS if d in ds.test.unique()})
    row["mean F1"] = np.mean([ref[d] for d in ds.test.unique() if d in ref]); row["NSRDB Sp"] = ref.get("nsrdb"); rows.append(row)
    for cname, g in ds.groupby("config", sort=False):
        r = {"training set": f"{cname} ({int(g.train_recordings.iloc[0])} recordings, other databases)"}
        f = g.groupby("test").f1.mean(); r.update({NAMES[d]: f[d] for d in f.index}); r["mean F1"] = f.mean(); r["NSRDB Sp"] = g.nsrdb_sp.mean()
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- S1 Fig (database fingerprints)
FP_DBS = ["mitdb", "afdb", "ltaf", "nsrdb", "shdb", "sph", "sphdb", "iridia", "lithuania"]


def database_spectra(cfg, F, dbs=FP_DBS, n_seg=20, seed=0):
    """Per recording with at least 3 non-AF windows: the log10 median Welch spectrum (0.5-64 Hz, 0.5 Hz bins) of up to
    n_seg 10 s stretches from the middle of non-AF windows (nothing here measures AF), and the median of our 20 window
    features over its non-AF windows. Spectra are of the signal as stored (native rate, LTAFDB/NSRDB 130 Hz, Lithuania
    250 Hz), i.e. what any model reading the ECG would see."""
    from scipy.signal import welch
    rng = np.random.default_rng(seed); fgrid = np.arange(0.5, 64.01, 0.5); S, X, meta = [], [], []
    for db in [d for d in dbs if d in F]:
        data.ensure_signals(cfg, db)
        D = F[db]; fs = float(data.manifest(cfg, db)["fs"]); st = os.path.join(cfg["paths"]["store"], db)
        for r, name in enumerate(D["names"]):
            k = np.flatnonzero((D["rid"] == r) & (D["y"] == 0) & (D["t1"] - D["t0"] >= 10))
            if len(k) < 3:
                continue
            x = np.load(os.path.join(st, name + ".sig.npy"), mmap_mode="r"); Ps = []
            for w in rng.choice(k, min(n_seg, len(k)), replace=False):
                mid = 0.5 * (D["t0"][w] + D["t1"][w]); a = int((mid - 5) * fs); seg = np.asarray(x[max(a, 0):a + int(10 * fs)], np.float64)
                if len(seg) < 9 * fs or not np.isfinite(seg).all():
                    continue
                f, pw = welch(seg - seg.mean(), fs=fs, nperseg=int(4 * fs)); Ps.append(np.interp(fgrid, f, pw))
            if Ps:
                S.append(np.log10(np.median(Ps, 0) + 1e-14)); X.append(np.median(D["X"][k, :20], 0)); meta.append((NAMES[db], name))
    return dict(f=fgrid, S=np.array(S), X=np.array(X), db=np.array([m[0] for m in meta]), record=np.array([m[1] for m in meta]))


def fig_s1(Z, out):
    """(A) median spectrum of each database relative to the all-database median; (B) how well a random forest
    (4-fold cross-validation over recordings, stratified) identifies the database from the raw spectrum, from our 20
    features, and from our morphology and rhythm features alone; (C) confusion matrix of the spectrum classifier.
    Returns a table of balanced accuracies."""
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    f, S, X, y = Z["f"], Z["S"], Z["X"], Z["db"]
    labs = list(dict.fromkeys(y)); style()
    cols = dict(zip(labs, ["#4d4d4d", "#4c72b0", "#55a868", "#a6a6a6", "#c44e52", "#8172b2", "#ccb974", "#64b5cd", "#8c613c"]))
    cv = StratifiedKFold(4, shuffle=True, random_state=0); res = {}
    for k, Zx in {"raw ECG spectrum": S, "our 20 features (10 Hz)": X, "our 11 morphology features": X[:, sig.MORPH], "our 9 rhythm features": X[:, sig.RHYTHM]}.items():
        p = cross_val_predict(RandomForestClassifier(400, random_state=0, n_jobs=2), Zx, y, cv=cv); res[k] = (balanced_accuracy_score(y, p), p)
    fig = plt.figure(figsize=(7.2, 6.4)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1], width_ratios=[2.1, 1], hspace=0.75, wspace=0.12)
    a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[0, 1]); c = fig.add_subplot(gs[1, :])
    S0 = S - np.median(S, 0, keepdims=True)                                   # deviation from the all-database median spectrum
    for i, db in enumerate(labs):
        m = np.median(S0[y == db], 0); a.plot(f, 10 * m + 0, color=cols[db], lw=1.2, label=db)
    a.axhline(0, color="0.7", lw=0.6); a.set_xlim(0.5, 64); a.set_xlabel("Frequency (Hz)"); a.set_ylabel("Power vs all-database median (dB)")
    a.set_title("Every database has its own spectrum", loc="left")
    for x0, t in ((50, "50 Hz"), (60, "60 Hz")):
        a.axvline(x0, color="0.6", lw=0.6, ls=":"); a.text(x0, a.get_ylim()[1], t, fontsize=6, ha="center", va="bottom", color="0.4")
    a.legend(frameon=False, fontsize=6, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.2), handlelength=1.2, columnspacing=0.9)
    names = list(res); v = [100 * res[k][0] for k in names]
    b.barh(range(len(names))[::-1], v, color=["0.35", COLORS["ours"], "#7f9fd0", "#b8c8e6"], height=0.65)
    b.axvline(100 / len(labs), color="#c44e52", lw=0.9, ls="--"); b.text(100 / len(labs) + 1, -0.55, "chance", fontsize=6, color="#c44e52")
    for i, val, nm in zip(range(len(names))[::-1], v, names):
        b.text(val + 1, i, f"{val:.0f}%", va="center", fontsize=7); b.text(0.5, i + 0.42, nm, va="bottom", fontsize=6.5)
    b.set_yticks([]); b.spines["left"].set_visible(False); b.set_xlim(0, 70); b.set_ylim(-0.6, len(names) - 0.1); b.set_xlabel("Database identified (balanced accuracy, %)")
    b.set_title("Rhythm forgets the hospital", loc="left")
    p = res["raw ECG spectrum"][1]; cm = confusion_matrix(y, p, labels=labs).astype(float); cm = 100 * cm / cm.sum(1, keepdims=True)
    im = c.imshow(cm, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(len(labs)):
        for j in range(len(labs)):
            if cm[i, j] >= 0.5: c.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=6, color="white" if cm[i, j] > 60 else "0.15")
    c.set_xticks(range(len(labs)), labs); c.set_yticks(range(len(labs)), [f"{d} ({(y == d).sum()})" for d in labs])
    c.set_xlabel("Database predicted from the spectrum of non-AF ECG"); c.set_ylabel("True database (recordings)")
    c.set_title("Which database is this recording from? The spectrum of normal rhythm alone often says", loc="left")
    fig.colorbar(im, ax=c, fraction=0.02, pad=0.01, label="% of recordings")
    for ax, L, dx in ((a, "A", -0.09), (b, "B", -0.13), (c, "C", -0.07)): ax.text(dx, 1.07, L, transform=ax.transAxes, fontweight="bold", fontsize=10)
    _save(fig, out, "figS1_database_fingerprints")
    return pd.DataFrame(dict(input=names, balanced_accuracy=[100 * r[0] for r in res.values()], chance=100 / len(labs)))
