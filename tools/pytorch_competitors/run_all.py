#!/usr/bin/env python3
"""Add ECGFounder and Net1D to the paper's comparison in one command (after `python reproduce.py` has run the ArNets).

    python tools/pytorch_competitors/run_all.py                       # torch importable by this Python
    python tools/pytorch_competitors/run_all.py --torch-python /path/to/venv-torch/bin/python
    python reproduce.py --config configs/paper_4nets.yaml --skip-competitors      # then: every table with four networks

Steps, each skipped when its output exists (an interrupted run continues):
  1 clone ECGFounder and resnet1d next to this file (Git LFS switched off: the weights come from step 2)
  2 download both released weights and check them against their published sha256
  3 convert the pickled Net1D to a state dict (hong_convert.py)
  4 export every test database as int16 records (export_npz.py, with this Python: it needs the core requirements)
  5 score each database with both networks (run_ecgfounder.py, run_hong.py, with --torch-python; a GPU is advisable)
  6 merge their rows into results/competitors/<db>.csv.gz next to the ArNet rows (to_competitors.py)

The ArNet rows must be there first: reproduce.py decides whether to run ArNetECG/ArNet2 by whether those files exist.
"""
import argparse, hashlib, os, shutil, subprocess, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DBS = ["afdb", "ltaf", "shdb", "sph", "sphdb", "iridia", "lithuania", "nsrdb", "nstdb", "cinc2017"]
REPOS = {"ECGFounder": "https://github.com/PKUDigitalHealth/ECGFounder", "resnet1d_hong": "https://github.com/hsd1503/resnet1d"}
WEIGHTS = {
    "1_lead_ECGFounder.pth": ("https://huggingface.co/PKUDigitalHealth/ECGFounder/resolve/main/1_lead_ECGFounder.pth",
                              "f863a38897fb49a27fec7e44008ea3c7bdbd29c77fa4a02ecbb8c56df4f37603"),
    "resnet1d_hong/model_released.pth": ("https://media.githubusercontent.com/media/hsd1503/resnet1d/master/trained_model/model.pth",
                                         "65efeca3f6c445e7fdadf97c38ba28829d201b90163afea8a1f4b4b780c4a440"),
}


def run(cmd, **kw):
    print("  $", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, **kw)
    if r.returncode:
        sys.exit(f"FAILED (exit {r.returncode}): {' '.join(cmd)}")


def run_checked(cmd, **kw):
    """Like run, but also stop when the output reports a failed record (export_npz.py exits 0 after logging one)."""
    print("  $", " ".join(cmd), flush=True); bad = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw) as p:
        for line in p.stdout:
            print(line, end="", flush=True)
            if " FAILED " in line:
                bad.append(line.strip())
    if p.returncode or bad:
        sys.exit(f"FAILED (exit {p.returncode}, {len(bad)} record(s) failed): {' '.join(cmd)}")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def get(url, dst, want):
    if os.path.exists(dst) and sha256(dst) == want:
        return
    tmp = dst + ".part"
    print(f"  downloading {os.path.basename(dst)}", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "tenhz-af"}), timeout=300) as r, open(tmp, "wb") as out:
        shutil.copyfileobj(r, out, 1 << 22)
    got = sha256(tmp)
    if got != want:
        os.remove(tmp); sys.exit(f"FAILED: {os.path.basename(dst)} sha256 {got} is not the published {want}")
    os.replace(tmp, dst)


def models_in(f):
    import pandas as pd
    return set(pd.read_csv(f, usecols=["model"]).model) if os.path.exists(f) else set()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--torch-python", default=sys.executable, help="Python with torch, numpy, scipy, pandas (default: this one)")
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "paper_4nets.yaml"))
    ap.add_argument("--npz", default=os.path.join(ROOT, "data", "npz"), help="exported records (~1 byte per sample; delete afterwards)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "torch_competitors"))
    ap.add_argument("--db", nargs="*", default=DBS)
    a = ap.parse_args()
    comp = os.path.join(ROOT, "results", "competitors")
    lacking = [d for d in a.db if not {"ArNetECG", "ArNet2"} <= models_in(os.path.join(comp, f"{d}.csv.gz"))]
    if lacking:
        sys.exit(f"no ArNet rows yet for {lacking}: run `python reproduce.py` first (it scores ArNetECG and ArNet2)")

    print("== 1 clone", flush=True)
    for name, url in REPOS.items():
        d = os.path.join(HERE, name)
        if not os.path.isdir(os.path.join(d, ".git")):
            run(["git", "-c", "filter.lfs.smudge=", "-c", "filter.lfs.process=", "-c", "filter.lfs.required=false",
                 "clone", url, d], env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"))
    print("== 2 weights", flush=True)
    for rel, (url, want) in WEIGHTS.items():
        get(url, os.path.join(HERE, rel), want)
    print("== 3 convert Net1D", flush=True)
    sd = os.path.join(HERE, "resnet1d_hong", "model_released_state_dict.pt")
    if not os.path.exists(sd):
        run([a.torch_python, os.path.join(HERE, "hong_convert.py")])
    print("== 4 export records", flush=True)
    run_checked([sys.executable, os.path.join(HERE, "export_npz.py"), ROOT, a.config, a.npz, *a.db], cwd=ROOT)   # skips exported records
    print("== 5 score", flush=True)
    for d in a.db:
        run([a.torch_python, os.path.join(HERE, "run_ecgfounder.py"), a.npz, d, os.path.join(HERE, "1_lead_ECGFounder.pth"),
             os.path.join(a.out, "ecgfounder", f"{d}.csv.gz")], cwd=ROOT)
        run([a.torch_python, os.path.join(HERE, "run_hong.py"), a.npz, d, sd, os.path.join(a.out, "hong", f"{d}.csv.gz")], cwd=ROOT)
    print("== 6 merge", flush=True)
    run([sys.executable, os.path.join(HERE, "to_competitors.py"), comp, os.path.join(a.out, "ecgfounder"),
         os.path.join(a.out, "hong"), *a.db], cwd=ROOT)
    print("\ndone. Next: python reproduce.py --config configs/paper_4nets.yaml --skip-competitors")


if __name__ == "__main__":
    main()
