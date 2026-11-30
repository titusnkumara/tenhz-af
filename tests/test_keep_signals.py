"""keep_signals: false (features straight from raw, no .sig.npy) must give bit-identical features to the store path, and
stages that need the signal must get it back on demand. Run:  python tests/test_keep_signals.py"""
import glob, os, sys, tempfile, textwrap
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from afpipe import data, experiment as E
from test_synthetic import make_record


def cfg_for(tmp, tag, keep):
    text = textwrap.dedent(f"""
        workers: 2
        keep_signals: {str(keep).lower()}
        paths: {{raw: {tmp}/raw, store: {tmp}/{tag}/store, cache: {tmp}/{tag}/cache, results: {tmp}/{tag}/results}}
        detector: builtin
        databases:
          syn_a: {{source: manual, fmt: wfdb, lead: 0, beat_ext: qrs}}
          syn_b: {{source: manual, fmt: wfdb, lead: 0, beat_ext: qrs, resample_to: 130, ingest_workers: 1}}
    """)
    f = os.path.join(tmp, f"{tag}.yaml"); open(f, "w").write(text); return data.load_config(f)


def main():
    tmp = tempfile.mkdtemp(prefix="afpipe_keep_"); rng = np.random.default_rng(2)
    for db, fs in (("syn_a", 250), ("syn_b", 200)):
        for i in range(3):
            make_record(os.path.join(tmp, "raw", db), f"{i + 1:02d}", fs, 10, rng)
    dbs = ["syn_a", "syn_b"]
    A = E.features(cfg_for(tmp, "store", True), dbs)
    cb = cfg_for(tmp, "raw", False); B = E.features(cb, dbs)
    same = all(np.array_equal(A[d][k], B[d][k]) for d in dbs for k in A[d])
    nsig = len(glob.glob(os.path.join(cb["paths"]["store"], "*", "*.sig.npy")))
    hours = [data.manifest(cfg_for(tmp, t, k), d)["hours"] for t, k in (("store", True), ("raw", False)) for d in dbs]
    data.ensure_signals(cb, "syn_b"); back = len(glob.glob(os.path.join(cb["paths"]["store"], "syn_b", "*.sig.npy")))
    ok = same and nsig == 0 and hours[:2] == hours[2:] and back == 3
    print(f"identical features: {same}; signal files without store: {nsig}; manifest hours equal: {hours[:2] == hours[2:]}; "
          f"signals restored on demand: {back}/3")
    print("KEEP_SIGNALS TEST", "PASSED" if ok else "FAILED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
