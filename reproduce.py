#!/usr/bin/env python3
"""Reproduce the paper's tables and figures.

    python download.py                 # once: every database into data/raw/
    python reproduce.py                # ingest -> detect + features -> 10 seeds -> competitors -> tables and figures

Steps that are already done are loaded from disk (store, feature cache, models, competitor outputs), so a rerun after an
interruption continues where it stopped. The competitor step (ArNetECG, ArNet2) needs requirements-arnet.txt and AFtoolkit
(git clone -b release https://github.com/aim-lab/AFtoolkit inside or next to this folder). If TensorFlow is not importable
here, pass --competitor-python /path/to/python-with-tensorflow, or --skip-competitors to leave those columns empty.

Stages: 1 models, 2 predictions, 3 competitors, 4 tables and figures, 5 simulated human review, 6 training-data
experiment (leave-one-database-out retraining; --skip-datasize to omit). A preflight check runs first and prints the fix for
each problem it finds (python reproduce.py --check runs only that); see afpipe/env.py for the server lessons behind it.
--package writes results/<run>_results.zip (tables, figures, report, predictions, competitor outputs) for copying off a server.

Outputs: results/paper/tables/*.csv, results/paper/figures/*.png|pdf and results/paper/report.md.
"""
import argparse, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from afpipe import env as ENV
ENV.limit_threads(HERE)                       # one BLAS/OpenMP/numba thread per worker; set before numpy is imported
import numpy as np
import pandas as pd
from afpipe import data, experiment as E, paper as P
EXTRA = ["nstdb", "cinc2017"]


def md_table(df, floatfmt=2):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.values)


def has_raw(cfg, db):
    raw = os.path.join(cfg["paths"]["raw"], db)
    return os.path.isdir(raw) and len(os.listdir(raw)) > 0


def tf_available(py):
    try:
        return subprocess.run([py, "-c", "import tensorflow, neurokit2"], capture_output=True, timeout=300).returncode == 0
    except Exception:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "configs", "paper.yaml"))
    ap.add_argument("--skip-competitors", action="store_true")
    ap.add_argument("--competitor-python", help="Python interpreter that has requirements-arnet.txt installed")
    ap.add_argument("--toolkit", help="AFtoolkit folder (default ./AFtoolkit or ../AFtoolkit)")
    ap.add_argument("--allow-missing", action="store_true", help="skip databases that are not downloaded instead of stopping")
    ap.add_argument("--skip-review", action="store_true", help="omit stage 5 (simulated human review)")
    ap.add_argument("--skip-datasize", action="store_true", help="omit stage 6 (leave-one-database-out retraining)")
    ap.add_argument("--datasize-seeds", type=int, default=5, help="seeds per configuration in stage 6 (default 5)")
    ap.add_argument("--review-draws", type=int, default=20, help="random strip draws per seed in stage 5 (default 20)")
    ap.add_argument("--check", action="store_true", help="run the preflight check only")
    ap.add_argument("--package", action="store_true", help="zip the results for copying (no zip binary needed)")
    a = ap.parse_args(argv); t_start = time.time()
    cfg = data.load_config(a.config); seeds = cfg.get("seeds") or [cfg["ensemble"]["seed"]]
    print(f"== preflight (workers {cfg['workers']}, Python {sys.version.split()[0]}, numpy {np.__version__})", flush=True)
    comp_done = all(os.path.exists(os.path.join(cfg["paths"]["results"], "competitors", f"{d}.csv.gz")) for d in cfg["test"] if d not in cfg["train"])
    errs, _ = ENV.preflight(HERE, a.competitor_python, need_competitors=not (a.skip_competitors or comp_done),
                            store_built=os.path.isdir(cfg["paths"]["store"]))
    if a.check:
        sys.exit(1 if errs else 0)
    if errs:
        sys.exit("preflight failed: fix the errors above (or --skip-competitors if they concern TensorFlow/AFtoolkit)")
    wanted = list(dict.fromkeys(cfg["train"] + cfg["test"] + EXTRA))
    missing = [d for d in wanted if not has_raw(cfg, d)]
    if missing and not a.allow_missing:
        sys.exit(f"not downloaded: {missing}\n  python download.py --db {' '.join(missing)}   (or --allow-missing to skip them)")
    if any(d in missing for d in cfg["train"]):
        sys.exit(f"training database missing: {cfg['train']}")
    tests = [d for d in cfg["test"] if d not in missing]; extra = [d for d in EXTRA if d not in missing]
    out = os.path.join(cfg["paths"]["results"], cfg["run_name"]); tab = os.path.join(out, "tables"); fig = os.path.join(out, "figures")
    os.makedirs(tab, exist_ok=True); os.makedirs(fig, exist_ok=True)

    print(f"== 1/6 models: {len(seeds)} seeds, detector {cfg['detector']}, trained on {cfg['train']}", flush=True)
    models = E.train_seeds(cfg, seeds)
    print(f"== 2/6 predictions on {tests + extra}", flush=True)
    preds = E.predict(cfg, models, tests + extra)

    print("== 3/6 competitors (ArNetECG, ArNet2)", flush=True)
    comp_dbs = [d for d in tests + extra if d not in cfg["train"]]
    todo = [d for d in comp_dbs if not os.path.exists(os.path.join(cfg["paths"]["results"], "competitors", f"{d}.csv.gz"))]
    if a.skip_competitors:
        print("   skipped (--skip-competitors)")
    elif todo:
        py = a.competitor_python or sys.executable
        if not tf_available(py):
            print(f"   TensorFlow/neurokit2 not importable by {py}: competitor columns stay empty.\n   Install requirements-arnet.txt "
                  "(Python <= 3.12) and rerun, or pass --competitor-python.", flush=True)
        else:
            cmd = [py, "-m", "afpipe.competitors", "-c", a.config, "--db", *todo] + (["--toolkit", a.toolkit] if a.toolkit else [])
            env = dict(os.environ, PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
            r = subprocess.run(cmd, cwd=HERE, env=env)
            if r.returncode:
                print("   competitor step failed; tables are written without the missing columns", flush=True)
    else:
        print("   outputs present for every database")

    P.set_competitors(cfg.get("competitors"))
    print(f"== 4/6 tables and figures (networks: {P.comp_title()})", flush=True)
    F = E.features(cfg, list(dict.fromkeys(cfg["train"] + tests + extra)))
    rep = ["# Reproduced results\n", f"Config: `{os.path.relpath(a.config, HERE)}`; detector {cfg['detector']}; trained on "
           f"{', '.join(cfg['train'])}; {len(seeds)} seeds. Generated {time.strftime('%Y-%m-%d %H:%M')}.\n"]

    def emit(name, df, title, note=""):
        if df is None or len(df) == 0:
            return
        df.to_csv(os.path.join(tab, f"{name}.csv"), index=False)
        rep.append(f"\n## {title}\n\n" + (f"{note}\n\n" if note else "") + md_table(df))
        print(f"   {name}.csv", flush=True)

    emit("table_S1_databases", P.table_s1(cfg, F, list(dict.fromkeys(cfg["train"] + tests + extra))), "Table S1. Databases")
    summ, per_seed, per_rec = E.score(cfg, {d: preds[d] for d in tests})
    E.write_scores(cfg, summ, per_seed, per_rec)
    emit("table_S2_cross_database", P.table_s2(summ), "Table S2. Cross-database performance of our detector",
         "Mean ± SD over seeds; 95% CI resamples patients (recordings where no patient id exists); AUC of the raw probability.")
    T1 = P.table_1(cfg, preds)
    emit("table_1_vs_arnet", T1, f"Table 1. Ours vs {P.comp_title()} under identical labels",
         "F1 (%) on each model's own windows; specificity for NSRDB and NSTDB. Differences: ours − competitor, 95% CI resampling records.")
    P.fig_2(T1, fig)
    emit("table_S10_sampling_uncertainty", P.sampling_uncertainty(cfg, preds), f"Table S10. Patient-sampling uncertainty of all {['one', 'two', 'three', 'four', 'five', 'six', 'seven'][len(P.COMP)]} models",
         P.sampling_uncertainty.__doc__)
    emit("table_3_error_decomposition", P.table_3(preds, cfg["senior"]), "Table 3. Error decomposition (F1 points)", P.table_3.__doc__.split("\n", 1)[1].strip())
    emit("table_S3_ablation", P.table_s3(cfg, preds), "Table S3. Ablation of the senior stage", P.table_s3.__doc__)
    es = P.ensemble_size(cfg, models, preds); es.to_csv(os.path.join(tab, "figS4_ensemble_size.csv"), index=False); P.fig_s4(es, fig)
    emit("figS4_ensemble_size_summary", es.groupby("size", sort=False).agg(juniors=("juniors", "mean"), mean_f1=("mean_f1", "mean"), sd=("mean_f1", "std")).reset_index(),
         "Fig S4 data. Mean F1 over AF databases against ensemble size (juniors added in order of validation G-mean)")
    if "nstdb" in preds:
        ns = P.nstdb_table(preds); ns.to_csv(os.path.join(tab, "figS3_nstdb.csv"), index=False); P.fig_s3(ns, fig)
        emit("figS3_nstdb_summary", ns.groupby(["segment", "snr_db"]).spec.agg(["mean", "std"]).reset_index(), "Fig S3 data. NSTDB specificity by SNR")
    emit("figS5_error_concentration", P.fig_s5(preds, fig), "Fig S5 data. Recordings holding half of all errors")
    fc = P.feature_contributions(models, preds); P.fig_s6(fc, fig); emit("figS6_feature_contributions", fc, "Fig S6 data. Feature contributions")
    emit("table_S4_burden_error", P.table_s4(cfg, preds), "Table S4. Absolute AF-burden error per recording (percentage points)", P.table_s4.__doc__)
    emit("table_2_lithuania_30s", P.table_2(cfg, preds), "Table 2. Lithuanian cohort on one 30 s epoch grid", P.table_2.__doc__)
    emit("table_S9_home_ground", P.table_s9(cfg, preds), "Table S9. Home-ground index: whom the reference sides with when both networks dispute our call", P.table_s9.__doc__)
    emit("table_cinc2017", P.table_cinc(cfg, preds), "CinC 2017: recordings with at least one 64-beat window", P.table_cinc.__doc__)
    # benchmark dependence and patient-level disagreement (Figs 4-6)
    S6 = P.benchmark_subsets(T1)
    if len(S6):
        emit("table_S6_benchmark_subsets", S6, "Table S6. Every subset of the AF databases: equal-weight mean F1 and winner",
             P.benchmark_subsets.__doc__); P.fig_4(T1, S6, fig)
        emit("fig4_winner_share", (S6.groupby("k").winner.value_counts(normalize=True).unstack(fill_value=0) * 100).reset_index(),
             "Fig 4B data. Share of subsets won by each model, by number of databases")
    Zs = P.database_spectra(cfg, F)
    if len(Zs["db"]):
        np.savez_compressed(os.path.join(tab, "figS1_spectra.npz"), **Zs)
        emit("figS1_identification", P.fig_s1(Zs, fig), "S1 Fig data. Database identified from non-AF ECG (balanced accuracy, %)", P.fig_s1.__doc__)
    er = P.record_errors(cfg, preds)
    if len(er):
        er.to_csv(os.path.join(tab, "fig5_record_errors.csv"), index=False); fr = P.fragility(er)
        if len(P.COMP) > 2:                              # more networks: one column per network (Fig 6 stays on ArNetECG)
            ers = {c: P.record_errors(cfg, preds, c) for c in P.COMP}; ers = {c: e for c, e in ers.items() if len(e)}
            frs = {c: P.fragility(e) for c, e in ers.items()}
            pd.concat([e.assign(network=c) for c, e in ers.items()]).to_csv(os.path.join(tab, "fig5_record_errors_all.csv"), index=False)
            P.fig_5_multi(ers, frs, fig)
            emit("fig5_fragility", pd.concat([f.assign(network=c) for c, f in frs.items()], ignore_index=True),
                 "Fig 5B data. F1 difference ours − network as recordings are removed", P.fragility.__doc__)
        else:
            P.fig_5(er, fr, fig)
            emit("fig5_fragility", fr, "Fig 5B data. F1 difference ours − ArNetECG as recordings are removed", P.fragility.__doc__)
        emit("fig6_recordings", P.fig_6(cfg, preds, P.pick_opposite(er), fig), "Fig 6. Recordings with opposite verdicts", P.pick_opposite.__doc__)

    if not a.skip_review:
        print("== 5/6 simulated human review", flush=True)
        from afpipe import review
        rv = review.run(preds, cfg["senior"], [d for d in P.AF_DBS if d in preds], draws=a.review_draws, workers=cfg["workers"])
        rv.to_csv(os.path.join(tab, "review_runs.csv.gz"), index=False); P.fig_7(rv, fig)
        emit("table_4_review", P.table_review(rv), "Table 4. Simulated review: mean F1 after a reviewer confirms a few strips", review.__doc__.strip())
        emit("table_S7_review_flagged", P.table_review_flagged(rv), "Table S7. Lithuanian cohort: reviewing the recordings flagged as AF", P.table_review_flagged.__doc__)

    if not a.skip_datasize:
        print("== 6/6 training-data experiment (leave-one-database-out retraining)", flush=True)
        from afpipe import datasize
        f_ds = os.path.join(tab, "datasize_runs.csv")
        dbs_ds = [d for d in P.AF_DBS if d in preds]
        ds = datasize.run(cfg, F, dbs_ds, seeds[:a.datasize_seeds]); ds.to_csv(f_ds, index=False)
        emit("table_5_training_data", P.table_datasize(ds, preds), "Table 5. More training data: leave-one-database-out retraining", datasize.__doc__.strip())

    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("".join(rep))
    if a.package:
        z = ENV.package(cfg["paths"]["results"], cfg["run_name"], os.path.join(cfg["paths"]["results"], f"{cfg['run_name']}_results.zip"))
        print(f"packaged -> {z} ({os.path.getsize(z) / 1e6:.0f} MB)")
    print(f"\ndone in {(time.time() - t_start) / 60:.1f} min -> {out}/report.md")


if __name__ == "__main__":
    main()
