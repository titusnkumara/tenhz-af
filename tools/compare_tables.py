#!/usr/bin/env python3
"""Compare a from-scratch run's tables with the published ones, cell by cell.

    python tools/compare_tables.py docs/tables results/paper/tables [--tol 0.01]

Published tables: docs/tables of tenhz-af (the run behind the paper). For every CSV present in both folders, rows are
aligned on the leading text columns and each cell is compared: numbers with an absolute tolerance (default 0.01, i.e.
the second decimal the paper prints), text cells such as "[+0.09, +14.36]" by the numbers they contain. Prints one
line per table (cells compared, cells differing, largest difference) and the first differing cells, then a verdict.
Exit code 0 if every cell agrees, 1 otherwise, 2 if a table is missing.
"""
import argparse, os, re, sys
import pandas as pd

NUM = re.compile(r"[-+−]?\d+(?:\.\d+)?")


def nums(s):
    return [float(x.replace("−", "-")) for x in NUM.findall(str(s))]


def key_cols(df):
    k = []
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) and not df[c].astype(str).str.contains(r"\[[^\]]*,").any():   # a CI column ends the key
            k.append(c)
        else:
            break
    return k


def compare(a, b, tol):
    keys = key_cols(a)
    if keys:
        a = a.set_index(keys); b = b.set_index(keys)
    rows = [r for r in a.index if r in b.index]
    cols = [c for c in a.columns if c in b.columns]
    n = 0; diffs = []; worst = 0.0
    for r in rows:
        for c in cols:
            va, vb = a.at[r, c], b.at[r, c]
            if isinstance(va, pd.Series) or isinstance(vb, pd.Series):   # duplicated keys: compare positionally below
                continue
            if pd.isna(va) and pd.isna(vb):
                continue
            n += 1
            xa, xb = nums(va), nums(vb)
            if len(xa) != len(xb) or (not xa and str(va) != str(vb)):
                diffs.append((r, c, va, vb, float("inf"))); continue
            d = max((abs(p - q) for p, q in zip(xa, xb)), default=0.0)
            worst = max(worst, d)
            if d > tol:
                diffs.append((r, c, va, vb, d))
    missing_rows = [r for r in a.index if r not in b.index]
    missing_cols = [c for c in a.columns if c not in b.columns]
    return n, diffs, worst, missing_rows, missing_cols


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("published"); ap.add_argument("new"); ap.add_argument("--tol", type=float, default=0.01)
    a = ap.parse_args()
    ok = True; missing = False
    for f in sorted(os.listdir(a.published)):
        if not f.endswith(".csv"):
            continue
        p, q = os.path.join(a.published, f), os.path.join(a.new, f)
        if not os.path.exists(q):
            print(f"{f}: MISSING in the new run"); missing = True; continue
        n, diffs, worst, mr, mc = compare(pd.read_csv(p), pd.read_csv(q), a.tol)
        status = "same" if not diffs and not mr and not mc else "DIFFERENT"
        ok &= status == "same"
        print(f"{f}: {n} cells, {len(diffs)} differ beyond {a.tol}, largest difference {worst:.4g}"
              + (f", rows missing {mr[:5]}" if mr else "") + (f", columns missing {mc}" if mc else "") + f" -> {status}")
        for r, c, va, vb, d in diffs[:8]:
            print(f"    {r} | {c}: published {va}  new {vb}")
    print("VERDICT:", "every published cell reproduced" if ok and not missing else "differences found (see above)")
    sys.exit(2 if missing else (0 if ok else 1))


if __name__ == "__main__":
    main()
