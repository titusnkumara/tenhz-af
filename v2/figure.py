"""The v2.2 comparison figure (docs/figures/v2_comparison.png) from v2/comparison.csv.

    python -m v2.figure [--csv v2/comparison.csv] [--out docs/figures/v2_comparison.png]

a: window F1 on the seven development Holter databases; b: the two unseen databases with 95% intervals (patients
resampled); c: mean F1 over the unseen databases against the number of parameters."""
import argparse, os, re
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = ["AFDB", "LTAFDB", "SHDB-AF", "SPH", "SPHDB", "IRIDIA-AF", "Lithuania"]
UNSEEN = [("VitalDB", "VitalDB"), ("MIMIC-III", "MIMIC-III")]
STYLE = {"v2.2": ("#c0392b", "D", 9), "v1 (paper)": ("#555555", "s", 7), "ArNetECG": ("#4a74a8", "o", 7),
         "ArNet2": ("#6fb7b0", "o", 7), "ECGFounder": ("#b27aa6", "^", 7), "Net1D": ("#e3a23a", "v", 7)}
LABEL = {"v1 (paper)": "v1"}


def _ci(s):
    m = re.match(r"\s*([-\d.]+)\s*\[\s*([-\d.]+),\s*([-\d.]+)\]", str(s))
    return tuple(float(v) for v in m.groups()) if m else (float(s), np.nan, np.nan)


def draw(T, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
    fig = plt.figure(figsize=(10.8, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[3.1, 1.5, 1.55], wspace=0.45)
    a, b, c = (fig.add_subplot(gs[0, i]) for i in range(3))
    models = list(T.model); k = len(models); off = np.linspace(-0.3, 0.3, k)
    for j, m in enumerate(models):
        col, mk, sz = STYLE[m]; r = T[T.model == m].iloc[0]
        kw = dict(color=col, marker=mk, s=sz ** 2 * (1.25 if m == "v2.2" else 1), zorder=4 if m == "v2.2" else 3,
                  edgecolors="k" if m == "v2.2" else "none", linewidths=0.8)
        a.scatter(np.arange(len(DEV)) + off[j], [r[d] for d in DEV], label=m, **kw)
        for i, (col_name, _) in enumerate(UNSEEN):
            v, lo, hi = _ci(r[col_name]); x = i + off[j] * 1.2
            b.plot([x, x], [lo, hi], color=col, lw=1.6, zorder=2); b.scatter([x], [v], **kw)
        mean_unseen = np.mean([_ci(r[cn])[0] for cn, _ in UNSEEN])
        c.scatter([r["parameters"]], [mean_unseen], **kw)
        c.annotate(LABEL.get(m, m), (r["parameters"], mean_unseen), xytext=(9, -1 if m != "ArNet2" else 9),
                   textcoords="offset points", color=col, va="center", fontsize=11)
    a.set_xticks(range(len(DEV))); a.set_xticklabels(DEV, rotation=30, ha="right"); a.set_ylim(50, 101.5)
    a.set_ylabel("Window F1 (%)"); a.legend(ncol=2, frameon=False, loc="lower left")
    a.set_title("Seven Holter databases\n(v2.2: every number fitted on MITDB)", loc="left")
    b.set_xticks(range(len(UNSEEN))); b.set_xticklabels([u for _, u in UNSEEN]); b.set_xlim(-0.6, len(UNSEEN) - 0.4)
    b.set_ylabel("Window F1 (%), 95% CI")
    b.set_title("Unseen databases", loc="left")
    c.set_xscale("log"); c.set_xlim(50, 1e9); c.set_xticks([1e2, 1e4, 1e6, 1e8]); c.set_xticklabels(["100", "10k", "1M", "100M"])
    lows = [np.mean([_ci(T[T.model == m].iloc[0][cn])[0] for cn, _ in UNSEEN]) for m in models]
    c.set_ylim(np.floor(min(lows)) - 1, 100)
    c.set_xlabel("Parameters (log scale)"); c.set_ylabel("Mean F1, unseen (%)")
    c.set_title(r"$\geq$10,000$\times$ fewer parameters", loc="left")
    for ax, L in zip((a, b, c), "abc"):
        ax.text(-0.13 if ax is a else -0.3, 1.04, L, transform=ax.transAxes, fontweight="bold", fontsize=15, va="bottom")
    os.makedirs(os.path.dirname(out), exist_ok=True); fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=os.path.join(ROOT, "v2", "comparison.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "figures", "v2_comparison.png"))
    a = ap.parse_args(argv); print(draw(pd.read_csv(a.csv), a.out))


if __name__ == "__main__":
    main()
