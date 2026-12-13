#!/usr/bin/env python3
"""Download every database used by the paper, in parallel, into data/raw/<db>/ (standard library only).

    python download.py                       # everything (~37 GB of archives, ~60 GB after extraction)
    python download.py --db mitdb afdb       # a subset
    python download.py --list                # sources and sizes, no download
    python download.py --jobs 6              # concurrent downloads across all sources (default 6)
    python download.py --db sph --import ~/Downloads/SPH_DATA.zip   # files fetched in a browser (zip, folder or files)

Sources: PhysioNet databases as one ZIP each (AWS open-data mirror physionet-open.s3.amazonaws.com; NSTDB from physionet.org),
Zenodo (IRIDIA-AF, Lithuanian cohort ECG files) and Mendeley Data (SPH, SPHDB). Downloads resume after an interruption,
are checked against the size and the published checksum (Zenodo md5, Mendeley sha256), then extracted. A database is
skipped when data/raw/<db>/.complete exists (use --force to fetch again). Archives are deleted after extraction unless
--keep-archives is given.

Mendeley Data (SPH, SPHDB) answers file downloads from many servers and cloud machines with HTTP 403 (a browser check);
its file listing still works. Download those datasets in a browser ("Download All" on the dataset page) and pass the zip,
the unpacked folder or the files to --import: every file is matched by name and checked against the size and sha256 that
Mendeley publishes before it is installed, exactly as a download would be.
"""
import argparse, hashlib, json, os, shutil, sys, threading, time, urllib.error, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

S3 = "https://physionet-open.s3.amazonaws.com"
UA = {"User-Agent": "af-tenhz-download/1.0"}

# db: (source, details). 'physionet' = list of (url, archive name); zenodo/mendeley = API id plus file filter.
DATABASES = {
    "mitdb":     ("physionet", [(f"{S3}/mitdb/mitdb-1.0.0.zip", "mitdb-1.0.0.zip")]),
    "afdb":      ("physionet", [(f"{S3}/afdb/afdb-1.0.0.zip", "afdb-1.0.0.zip")]),
    "ltaf":      ("physionet", [(f"{S3}/ltafdb/ltafdb-1.0.0.zip", "ltafdb-1.0.0.zip")]),
    "nsrdb":     ("physionet", [(f"{S3}/nsrdb/nsrdb-1.0.0.zip", "nsrdb-1.0.0.zip")]),
    "nstdb":     ("physionet", [("https://physionet.org/content/nstdb/get-zip/1.0.0/", "nstdb-1.0.0.zip")]),
    "shdb":      ("physionet", [(f"{S3}/shdb-af/shdb-af-1.0.1.zip", "shdb-af-1.0.1.zip")]),
    "cinc2017":  ("physionet", [(f"{S3}/challenge-2017/1.0.0/training2017.zip", "training2017.zip"),
                                (f"{S3}/challenge-2017/1.0.0/REFERENCE-v3.csv", "REFERENCE-v3.csv")]),
    "iridia":    ("zenodo", dict(record="8405941", keep=lambda n: n.endswith(".zip") or n.endswith(".csv"))),
    "lithuania": ("zenodo", dict(record="23921320", keep=lambda n: n.endswith("_ECG.mat") or n in ("subject_info.xlsx", "LICENSE.txt"))),
    "sph":       ("mendeley", dict(dataset="65wxym9w9w", keep=lambda n: n.endswith(".mat") or n.endswith(".csv"))),
    "sphdb":     ("mendeley", dict(dataset="z5sh7pwypd", keep=lambda n: n.endswith(".mat") or n.endswith(".csv"))),
}
PAGES = {"sph": "https://data.mendeley.com/datasets/65wxym9w9w/1", "sphdb": "https://data.mendeley.com/datasets/z5sh7pwypd/2"}
PAPER = ["mitdb", "afdb", "ltaf", "nsrdb", "nstdb", "shdb", "sph", "sphdb", "iridia", "lithuania", "cinc2017"]


def _get_json(url, retries=10):
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return json.load(r)
        except Exception as e:
            if k == retries - 1:
                raise
            print(f"  retry listing {url.split('/')[-1]}: {e}", flush=True); time.sleep(min(60, 2 ** (k + 1)))


def _head(url):
    """Final URL after redirects, size (or None) and whether byte ranges are supported."""
    req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        cr = r.headers.get("Content-Range")
        size = int(cr.split("/")[1]) if cr and "/" in cr and cr.split("/")[1] != "*" else (
            int(r.headers["Content-Length"]) if r.status == 200 and r.headers.get("Content-Length") else None)
        return r.geturl(), size, r.status == 206


def resolve(db):
    """List the files of one database: dicts with url, name, size, checksum (algo, hex) or None."""
    src, info = DATABASES[db]
    if src == "physionet":
        out = []
        for url, name in info:
            final, size, _ = _head(url)
            out.append(dict(url=url, name=name, size=size, checksum=None))
        return out
    if src == "zenodo":
        d = _get_json(f"https://zenodo.org/api/records/{info['record']}")
        return [dict(url=f["links"]["self"], name=f["key"], size=int(f["size"]),
                     checksum=tuple(f["checksum"].split(":", 1)) if f.get("checksum") else None)
                for f in d["files"] if info["keep"](f["key"])]
    d = _get_json(f"https://data.mendeley.com/public-api/datasets/{info['dataset']}")
    out = []
    for f in d["files"]:
        c = f["content_details"]; n = f["filename"]
        if "." in n and not n.endswith(".sample") and info["keep"](n):
            out.append(dict(url=c["download_url"], name=n, size=int(c["size"]), checksum=("sha256", c["sha256_hash"])))
    return out


class Progress:
    def __init__(self, total):
        self.total, self.done, self.t0, self.lock, self.last = total, 0, time.time(), threading.Lock(), 0.0

    def add(self, n):
        with self.lock:
            self.done += n; now = time.time()
            if now - self.last > 15:
                self.last = now; rate = self.done / max(now - self.t0, 1e-9)
                eta = (self.total - self.done) / rate if rate > 0 and self.total else float("nan")
                print(f"  ... {self.done / 1e9:.2f} / {self.total / 1e9:.2f} GB, {rate / 1e6:.1f} MB/s, ETA {eta / 60:.0f} min", flush=True)


def _stream(url, part, prog, lo=0, hi=None, retries=8, total=None):
    """Append bytes lo..hi (inclusive; hi=None = to the end) of url to part, resuming from what part already holds.
    A connection the server closes early (Zenodo does this on long transfers) is resumed from the bytes received, not
    restarted: `total` (whole-file length, when known) or the range tells how many bytes to expect. `retries` counts
    attempts in a row that brought no new bytes; any progress resets the count and the back-off."""
    k = 0; last = -1
    while True:
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if hi is not None and have >= hi - lo + 1:
                return
            start = lo + have; rng = f"bytes={start}-" + ("" if hi is None else str(hi))
            hdr = dict(UA, **({"Range": rng} if start or hi is not None else {}))
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=300) as r:
                ctype = r.headers.get("Content-Type", "")
                if "json" in ctype and not url.endswith(".json"):                # e.g. Mendeley answers 200 with an error
                    raise IOError(f"server error body: {r.read(300)!r}")
                if "Range" in hdr and r.status != 206:
                    if hi is not None:
                        raise IOError("server ignored the byte range")
                    have = 0                                                  # whole-file fallback: start over
                with open(part, "ab" if have else "wb") as out:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        out.write(b); prog.add(len(b))
            want = (hi - lo + 1) if hi is not None else total
            got = os.path.getsize(part)
            if want is not None and got < want:
                raise IOError(f"connection closed after {got} of {want} bytes; resuming")
            return
        except Exception as e:
            now = os.path.getsize(part) if os.path.exists(part) else 0
            k = 0 if now > last else k + 1; last = now
            if k >= retries or (isinstance(e, urllib.error.HTTPError) and e.code == 403):     # refused: retrying won't help
                raise
            print(f"  retry {os.path.basename(part)}: {e}", flush=True); time.sleep(min(60, 2 ** k))


def fetch(f, path, prog, conns=4, split_mb=256):
    """Download one file to path (resumable), using `conns` byte-range connections for large files; verify it."""
    if os.path.exists(path) and (f["size"] is None or os.path.getsize(path) == f["size"]):
        prog.add(f["size"] or 0); return path
    part = path + ".part"; n = f["size"]
    ranged = n is not None and n >= split_mb * 1e6 and conns > 1 and _head(f["url"])[2]
    if not ranged:
        _stream(f["url"], part, prog, total=n)
    else:
        step = -(-n // conns); spans = [(a, min(a + step, n) - 1) for a in range(0, n, step)]
        pieces = [f"{part}{i}" for i in range(len(spans))]
        for p, (a, b) in zip(pieces, spans):                                       # count bytes already on disk once
            if os.path.exists(p):
                prog.add(min(os.path.getsize(p), b - a + 1))
        with ThreadPoolExecutor(len(spans)) as ex:
            list(ex.map(lambda ps: _stream(f["url"], ps[0], prog, *ps[1]), zip(pieces, spans)))
        with open(part, "wb") as out:
            for p in pieces:
                with open(p, "rb") as src:
                    shutil.copyfileobj(src, out, 1 << 24)
                os.remove(p)
    verify(f, part)
    os.replace(part, path); return path


def verify(f, part):
    """Check a file against the published size and checksum; remove it and raise if either differs."""
    got = os.path.getsize(part); n = f["size"]
    if n is not None and got != n:
        os.remove(part); raise IOError(f"{f['name']}: got {got} of {n} bytes (removed; rerun to fetch again)")
    if f["checksum"]:
        algo, want = f["checksum"]; h = hashlib.new(algo)
        with open(part, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        if h.hexdigest() != want:
            os.remove(part); raise IOError(f"{f['name']}: {algo} differs from the published one (removed)")


def _index(paths):
    """name -> (zip path or None, member or file path) for every file in the given zips, folders and files (.git skipped)."""
    idx = {}
    for p in paths:
        p = os.path.expanduser(p)
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs[:] = [d for d in dirs if d != ".git"]
                for n in files:
                    idx.setdefault(n, (None, os.path.join(root, n)))
        elif zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as z:
                for m in z.namelist():
                    if not m.endswith("/") and "/.git/" not in "/" + m:
                        idx.setdefault(os.path.basename(m), (p, m))
        elif os.path.isfile(p):
            idx.setdefault(os.path.basename(p), (None, p))
        else:
            sys.exit(f"--import: {p} not found")
    return idx


def import_local(db, files, paths, raw, dl, keep):
    """Install files fetched by hand (e.g. in a browser): match by name, verify like a download, then finish."""
    idx = _index(paths); missing = [f["name"] for f in files if f["name"] not in idx]
    if missing:
        raise IOError(f"{len(missing)} of {len(files)} files not found in {paths}: {', '.join(missing[:8])}"
                      + (" ..." if len(missing) > 8 else ""))
    os.makedirs(os.path.join(dl, db), exist_ok=True)
    for f in files:
        zp, m = idx[f["name"]]; dst = os.path.join(dl, db, f["name"]); part = dst + ".part"
        if zp:
            with zipfile.ZipFile(zp) as z, z.open(m) as src, open(part, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 22)
        else:
            shutil.copyfile(m, part)
        verify(f, part); os.replace(part, dst); print(f"[{db}] {f['name']} verified", flush=True)
    finish(db, files, raw, dl, keep)


def _extract(zpath, dest, strip_top=True):
    """Extract a ZIP into dest, dropping the archive's single top-level folder."""
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        tops = {n.split("/")[0] for n in names}
        cut = len(tops.pop()) + 1 if strip_top and len(tops) == 1 and all("/" in n for n in names) else 0
        for n in names:
            target = os.path.join(dest, n[cut:])
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(n) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 22)


def finish(db, files, raw, dl, keep):
    """Move or extract the downloaded files of one database into raw/<db>/ and mark it complete."""
    dest = os.path.join(raw, db); os.makedirs(dest, exist_ok=True)
    for f in files:
        p = os.path.join(dl, db, f["name"])
        if f["name"].endswith(".zip"):
            _extract(p, dest)
            if not keep:
                os.remove(p)
        else:
            shutil.copy2(p, os.path.join(dest, f["name"])) if keep else shutil.move(p, os.path.join(dest, f["name"]))
    with open(os.path.join(dest, ".complete"), "w") as fh:
        json.dump(dict(files=[f["name"] for f in files], date=time.strftime("%Y-%m-%d %H:%M")), fh)
    print(f"[{db}] ready in {dest}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", nargs="*", default=PAPER, help=f"databases (default all): {' '.join(DATABASES)}; "
                    "also vitaldb, mimicaf (v2.1's unseen tests; need `pip install openpyxl`)")
    ap.add_argument("--raw", default="data/raw"); ap.add_argument("--downloads", default="data/downloads")
    ap.add_argument("--jobs", type=int, default=6, help="concurrent downloads (default 6)")
    ap.add_argument("--conns", type=int, default=4, help="byte-range connections per file of 256 MB or more (default 4)")
    ap.add_argument("--list", action="store_true", help="show sources and sizes only")
    ap.add_argument("--keep-archives", action="store_true"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--import", dest="imports", nargs="+", metavar="PATH",
                    help="install the --db databases from files you downloaded yourself (zips, folders or files), "
                         "checked against the published sizes and checksums")
    a = ap.parse_args(argv)
    from . import unseen                                                     # VitalDB and MIMIC-III AF (v2.1's unseen tests)
    for d in [d for d in a.db if d in unseen.FETCH]:
        if a.list:
            print(f"[{d}] {unseen.SOURCES[d]}")
        elif a.force or not os.path.exists(os.path.join(a.raw, d, ".complete")):
            unseen.FETCH[d](a.raw)
        else:
            print(f"[{d}] already complete, skipped")
    a.db = [d for d in a.db if d not in unseen.FETCH]
    if not a.db:
        return
    if a.imports and a.db == PAPER:
        sys.exit("--import needs --db naming the database(s) the files belong to, e.g. --db sph")
    bad = [d for d in a.db if d not in DATABASES]
    if bad:
        sys.exit(f"unknown database(s) {bad}; choose from {list(DATABASES)}")
    todo = [d for d in a.db if a.force or not os.path.exists(os.path.join(a.raw, d, ".complete"))]
    for d in sorted(set(a.db) - set(todo)):
        print(f"[{d}] already complete, skipped")
    with ThreadPoolExecutor(min(len(todo), 8) or 1) as ex:                            # API listings in parallel
        listing = dict(zip(todo, ex.map(resolve, todo)))
    total = sum(f["size"] or 0 for fs in listing.values() for f in fs)
    for d, fs in listing.items():
        print(f"[{d}] {DATABASES[d][0]}: {len(fs)} file(s), {sum(f['size'] or 0 for f in fs) / 1e9:.2f} GB")
    print(f"total {total / 1e9:.1f} GB to fetch")
    if a.list or not todo:
        return
    if a.imports:
        for d in todo:
            try:
                import_local(d, listing[d], a.imports, a.raw, a.downloads, a.keep_archives)
            except IOError as e:
                sys.exit(f"[{d}] not imported: {e}")
        return
    os.makedirs(a.raw, exist_ok=True); os.makedirs(a.downloads, exist_ok=True)
    free = shutil.disk_usage(os.path.abspath(a.raw)).free
    if free < 1.8 * total:
        print(f"warning: {free / 1e9:.0f} GB free; archives plus extracted data need about {1.8 * total / 1e9:.0f} GB", flush=True)
    prog = Progress(total); left = {d: len(fs) for d, fs in listing.items()}; lock = threading.Lock(); fin = []
    tasks = sorted(((d, f) for d, fs in listing.items() for f in fs), key=lambda t: -(t[1]["size"] or 0))  # largest first
    for d in listing:
        os.makedirs(os.path.join(a.downloads, d), exist_ok=True)
    failed = []
    with ThreadPoolExecutor(a.jobs) as ex, ThreadPoolExecutor(2) as post:
        fut = {ex.submit(fetch, f, os.path.join(a.downloads, d, f["name"]), prog, a.conns): (d, f) for d, f in tasks}
        for fu in as_completed(fut):
            d, f = fut[fu]
            try:
                fu.result()
            except Exception as e:
                failed.append(d); print(f"[{d}] FAILED {f['name']}: {e}", flush=True); continue
            with lock:
                left[d] -= 1; last = left[d] == 0
            if last and d not in failed:
                fin.append(post.submit(finish, d, listing[d], a.raw, a.downloads, a.keep_archives))
        for x in fin:
            x.result()
    print(f"done in {(time.time() - prog.t0) / 60:.0f} min" + (f"; failed: {sorted(set(failed))} (rerun to resume)" if failed else ""))
    for d in sorted(set(failed) & set(PAGES)):
        print(f"[{d}] Mendeley refuses downloads from some machines (HTTP 403). Download it in a browser from {PAGES[d]}\n"
              f"      (Download All), then: python download.py --db {d} --import <the zip or folder>", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
