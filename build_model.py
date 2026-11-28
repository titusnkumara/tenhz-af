#!/usr/bin/env python3
"""Build your own AF model and score it on other databases.

Starts from a config (default configs/paper.yaml) and applies the command-line overrides, then:
ingest (raw -> store, once) -> QRS detection + features (cached per database and detector) -> train one ensemble per seed
-> score every test database. Databases must have been downloaded first (python download.py --db ...).

Examples
    python build_model.py --name afdb_ltaf --train afdb ltaf --test mitdb shdb sph sphdb iridia nsrdb
    python build_model.py --name small --juniors 30 --seeds 1 2 3
    python build_model.py --name minel --detector minel
    python build_model.py --name custom --set ensemble.bag=[6,10] senior.hmm=[0.99,0.96] windows.beats=32
    python build_model.py --config my.yaml          # everything from your own YAML

Outputs in results/<name>/: seedNN/model.pkl, summary.csv (mean +- SD over seeds, patient-level 95% CI),
per_seed.csv, per_record.csv and predictions/<db>.npz (per-window probabilities and decisions).
"""
import argparse, ast, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from afpipe import data, experiment as E

HERE = os.path.dirname(os.path.abspath(__file__))


def apply_set(cfg, items):
    """--set a.b.c=value (value parsed as a Python literal when possible)."""
    for it in items or []:
        key, val = it.split("=", 1)
        try:
            val = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            pass
        d = cfg; ks = key.split(".")
        for k in ks[:-1]:
            d = d.setdefault(k, {})
        d[ks[-1]] = val
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "configs", "paper.yaml"))
    ap.add_argument("--name", help="run name (results/<name>/); default: the config's run_name")
    ap.add_argument("--train", nargs="+", help="training databases")
    ap.add_argument("--test", nargs="+", help="test databases (default: every configured database not used for training)")
    ap.add_argument("--seeds", nargs="+", type=int, help="ensemble seeds (one model per seed)")
    ap.add_argument("--juniors", type=int, help="number of juniors trained per ensemble (ensemble.n_juniors)")
    ap.add_argument("--detector", help="QRS detector: titen, minel, fusion (or one you add under detectors:)")
    ap.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="any other config value, e.g. senior.hmm=[0.99,0.96]")
    ap.add_argument("--force", action="store_true", help="retrain even if models exist")
    ap.add_argument("--list", action="store_true", help="list configured databases and whether they are downloaded")
    a = ap.parse_args(argv)
    cfg = data.load_config(a.config)
    if a.list:
        for db in cfg["databases"]:
            raw = os.path.join(cfg["paths"]["raw"], db)
            st = "downloaded" if os.path.isdir(raw) and os.listdir(raw) else "missing (python download.py --db %s)" % db
            print(f"  {db:10s} {st}")
        return
    if a.name: cfg["run_name"] = a.name
    if a.train: cfg["train"] = a.train
    if a.detector: cfg["detector"] = a.detector
    if a.juniors: cfg["ensemble"]["n_juniors"] = a.juniors
    apply_set(cfg, a.set)
    if a.test:
        cfg["test"] = a.test
    elif a.train:
        cfg["test"] = [d for d in cfg["databases"] if d not in a.train and d not in ("nstdb", "cinc2017")]
    seeds = a.seeds or cfg.get("seeds") or [cfg["ensemble"]["seed"]]
    unknown = [d for d in cfg["train"] + cfg["test"] if d not in cfg["databases"]]
    if unknown:
        sys.exit(f"not configured: {unknown}; add them under databases: in {a.config}")
    if cfg["detector"] not in cfg["detectors"]:
        sys.exit(f"unknown detector {cfg['detector']!r}; configured: {list(cfg['detectors'])}")
    print(f"run {cfg['run_name']}: detector {cfg['detector']}, train {cfg['train']}, test {cfg['test']}, seeds {seeds}, "
          f"{cfg['ensemble']['n_juniors']} juniors", flush=True)
    models = E.train_seeds(cfg, seeds, force=a.force)
    preds = E.predict(cfg, models, cfg["test"])
    summ, per_seed, per_rec = E.score(cfg, preds)
    out = E.write_scores(cfg, summ, per_seed, per_rec)
    print(); E.print_summary(summ)
    af = summ[(summ.role == "test") & (summ.af_windows > 0)]
    if len(af):
        print(f"\nmean F1 over {len(af)} test databases with AF: {af.f1_mean.mean():.2f}")
    print(f"\nresults in {out}")


if __name__ == "__main__":
    main()
