"""Run environment: thread limits, preflight checks with the fix for each failure, and result packaging.

Lessons from fresh Linux GPU servers, each turned into a check below:
  * A fresh Ubuntu image may have python3 but no venv/pip module: `sudo apt install python3.12-venv`.
  * TensorFlow 2.16 needs Python <= 3.12 and numpy < 2 (requirements-arnet.txt pins numpy 1.26.4).
  * An NVIDIA GPU is useless until the driver is installed and the machine rebooted, and plain `tensorflow` does not
    bring CUDA: install `tensorflow[and-cuda]==2.16.2`.  On CPU, ArNetECG on IRIDIA-AF and Lithuania takes hours.
  * Every worker process must use one BLAS/OpenMP/numba thread, or 29 workers x N threads oversubscribe the machine;
    TensorFlow gets a few intra-op threads.  `workers: 0` means all cores but one, so the machine stays usable.
  * A venv moved to another folder keeps its old absolute paths in bin/ scripts (pip, etc.): recreate it, or call
    `python -m pip`.  `python reproduce.py` itself still works.
  * There may be no `zip` binary: results are packaged with Python's zipfile (`--package`).
  * numba needs a writable cache directory; it is put under data/cache/numba.
  * Disk: about 60 GB for data/raw and 55 GB for the converted store.
"""
import os, shutil, subprocess, sys, zipfile

THREAD_VARS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1",
               "TF_NUM_INTEROP_THREADS": "1", "TF_NUM_INTRAOP_THREADS": "4", "TF_CPP_MIN_LOG_LEVEL": "2"}


def limit_threads(here):
    """Call before numpy is imported. Existing settings are respected."""
    for k, v in THREAD_VARS.items():
        os.environ.setdefault(k, v)
    os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(here, "data", "cache", "numba"))
    os.makedirs(os.environ["NUMBA_CACHE_DIR"], exist_ok=True)


def _run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except Exception as e:
        return 1, str(e)


def _venv_moved():
    if sys.prefix == sys.base_prefix:
        return None
    pip = os.path.join(sys.prefix, "bin", "pip")
    if os.path.exists(pip):
        with open(pip, errors="ignore") as f:
            first = f.readline().strip()
        if first.startswith("#!") and not os.path.exists(first[2:].split()[0]):
            return first[2:]
    return None


def preflight(here, competitor_python=None, need_competitors=True, store_built=False, verbose=True):
    """Returns (errors, warnings); each entry is (problem, fix)."""
    err, warn = [], []
    v = sys.version_info
    if v < (3, 10):
        err.append((f"Python {v.major}.{v.minor}", "use Python 3.10-3.12 (3.13 runs the core pipeline but not TensorFlow)"))
    moved = _venv_moved()
    if moved:
        warn.append((f"this venv was created elsewhere (bin/pip points to {moved})",
                     f"recreate it: rm -rf {sys.prefix} && python3 -m venv {sys.prefix} && {sys.prefix}/bin/python -m pip install -r requirements.txt -r requirements-arnet.txt; "
                     "or always use `python -m pip`"))
    for mod in ("numpy", "scipy", "pandas", "sklearn", "numba", "wfdb", "yaml", "matplotlib", "joblib", "h5py"):
        try:
            __import__(mod)
        except Exception as e:
            err.append((f"cannot import {mod} ({e.__class__.__name__})", "python -m pip install -r requirements.txt"))
    free = shutil.disk_usage(here).free / 1e9
    if not store_built and free < 120:
        warn.append((f"{free:.0f} GB free", "the raw data (~60 GB) and the converted store (~55 GB) need about 120 GB"))
    if need_competitors:
        py = competitor_python or sys.executable
        code, out = _run([py, "-c", "import sys, numpy, tensorflow as tf, neurokit2; print(sys.version_info[:2], numpy.__version__, tf.__version__, "
                                    "len(tf.config.list_physical_devices('GPU')))"], 300)
        has_nvidia = os.path.exists("/proc/driver/nvidia/version") or shutil.which("nvidia-smi") is not None
        hw_nvidia = has_nvidia or ("NVIDIA" in _run(["lspci"], 20)[1] if shutil.which("lspci") else False)
        if code:
            last = out.splitlines()[-1] if out else ""
            err.append((f"TensorFlow/neurokit2 not importable by {py}: {last[:160]}",
                        "Python <= 3.12, then: python -m pip install -r requirements-arnet.txt  "
                        "(GPU: python -m pip install 'tensorflow[and-cuda]==2.16.2' 'numpy==1.26.4'); or pass --skip-competitors"))
        else:
            mine = [l for l in out.splitlines() if l.startswith("(")]      # our print line; TensorFlow logs to stderr after it
            ngpu = int(mine[-1].split()[-1]) if mine and mine[-1].split()[-1].isdigit() else 0
            if hw_nvidia and not has_nvidia:
                warn.append(("an NVIDIA GPU is present but no driver is loaded",
                             "sudo apt install -y nvidia-driver-<ver>-server nvidia-utils-<ver>-server (see `ubuntu-drivers list --gpgpu`), then reboot"))
            elif has_nvidia and ngpu == 0:
                warn.append(("the NVIDIA driver is loaded but TensorFlow sees no GPU",
                             "python -m pip install 'tensorflow[and-cuda]==2.16.2' 'numpy==1.26.4'   (the plain wheel has no CUDA)"))
            elif ngpu == 0:
                warn.append(("no GPU: ArNetECG runs on the CPU", "expect 1-2 h for the competitor step (IRIDIA-AF and Lithuania dominate)"))
        tk = [p for p in (os.environ.get("AFTOOLKIT"), os.path.join(here, "AFtoolkit"), os.path.join(os.path.dirname(here), "AFtoolkit")) if p and os.path.isdir(p)]
        if not tk:
            err.append(("AFtoolkit not found", f"git clone -b release https://github.com/aim-lab/AFtoolkit {os.path.join(here, 'AFtoolkit')}"))
    if verbose:
        for tag, L in (("ERROR", err), ("warning", warn)):
            for p, f in L:
                print(f"   [{tag}] {p}\n            fix: {f}", flush=True)
        if not err and not warn:
            print("   environment OK", flush=True)
    return err, warn


def package(results_dir, name, out_path):
    """Zip the tables, figures, report, predictions and competitor outputs (no raw data, no models)."""
    keep = (".csv", ".csv.gz", ".md", ".png", ".pdf", ".npz", ".json")
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in (name, "competitors"):
            root = os.path.join(results_dir, sub)
            for dp, _, fs in os.walk(root):
                for f in fs:
                    if f.endswith(keep):
                        p = os.path.join(dp, f); z.write(p, os.path.relpath(p, results_dir))
    return out_path
