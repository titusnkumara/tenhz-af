"""VitalDB Arrhythmia and MIMIC-III AF: the two databases on which v2.1 was scored once, as unseen data.

    python download.py --db vitaldb mimicaf        # fetch and convert both into data/raw/<db>/

VitalDB (482 cases, 472 patients). Labels: VitalDB Arrhythmia Database v1.0.0 on PhysioNet (doi 10.13026/axd6-wm13): one
CSV per case with every annotated beat (time, beat type, rhythm label) over about 20 annotated minutes. Signal: lead II
(track SNUADC/ECG_II, 500 Hz) of the whole case from VitalDB's per-track CSV service (api.vitaldb.net/<track id>), read
as vitaldb 1.5.8's load_case read it in December 2026; no account or package needed. Written as WFDB records
data/raw/vitaldb/<case>.{hea,dat,atr} (16-bit, 2000 units/mV, clipped at +-16 mV).
Reference beats, fixed before any model ran on this database: every annotated beat whose rhythm label is AFIB/AFL (AF) or
one of NON_AF; beats labelled Noise, Unclassifiable or nothing are not reference beats. A rhythm mark ("(AFIB" or "(N")
sits one sample before the first beat and before each change of AF status. intervals.csv: first to last reference beat;
metadata.csv: case -> patient (subjectid).
The CSV service shifts each case by its own constant (median 0.5 s, the reason vitaldb 1.7 reads the .vital file instead);
moving the labels onto the beats changes no window label. Its signals now end 10-25 samples earlier than in December
2026, which moves a few windows: rebuilt today, VitalDB gives F1 97.17 (459 of 481 cases as scored then; 98.13 then).

MIMIC-III AF (45 subjects, 23 AF). Labels: Bashar et al.'s expert AF onset/offset sheet for the MIMIC-III Waveform
Database Matched Subset (Annotations_MIMIC_III_batch1.xlsx, UConn biosignal lab). Signal: lead II at 125 Hz of the
listed waveform records (PhysioNet mimic3wdb-matched 1.0, open access); gaps and segments without lead II are zeros.
Records used, as in the sheet's own rule ("if AF onset is found in the first waveform, the second is not annotated"):
for an AF subject, the waveform holding the onset, scored from onset to offset, all AF; for a non-AF subject, every
listed waveform of that subject, whole record, all non-AF. Written in the IRIDIA-AF layout
(record_<name>/<name>_ecg_00.h5 and _ecg_labels.csv) with metadata.csv (patient ids) and intervals.csv.

Scoring (v2/reproduce.py): v2.1 runs on the whole recording; only 64-beat windows lying inside the interval count.
"""
import csv, json, os, re, shutil, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

UA = {"User-Agent": "af-tenhz-download/1.0"}
VITAL_ZIP = "https://physionet.org/content/vitaldb-arrhythmia/get-zip/1.0.0/"
VITAL_API = "https://api.vitaldb.net"
BASHAR = "https://biosignal.media.uconn.edu/wp-content/uploads/sites/2503/2019/10/Annotations_MIMIC_III_batch1.xlsx"
MIMIC = "mimic3wdb-matched"
MIMIC_URL = "https://physionet.org/files/mimic3wdb-matched/1.0"
AF = ("AFIB/AFL",)                                                    # atrial flutter shares the label and counts as AF
NON_AF = ("N", "SND", "Patterned Ventricular Ectopy", "Patterned Atrial Ectopy", "WAP/MAT", "AVB", "SVTA", "VT")
FS_V, GAIN = 500, 2000.0


def _get(url, dst, tries=12):
    """Download url to dst. A transfer the server closes early is resumed from the bytes received (HTTP Range), so
    large files arrive even when every connection is cut short."""
    part = dst + ".part"
    for k in range(tries):
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            hdr = dict(UA, **({"Range": f"bytes={have}-"} if have else {}))
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=300) as r:
                if have and r.status != 206:                                   # no range support: start again
                    have = 0
                total = r.headers.get("Content-Length"); total = int(total) + have if total is not None else None
                with open(part, "ab" if have else "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 22)
            got = os.path.getsize(part)
            if total is not None and got != total:
                raise IOError(f"got {got} of {total} bytes")
            os.replace(part, dst); return dst
        except Exception as e:
            if getattr(e, "code", None) == 416:                               # range past the end: the part file is bad
                os.remove(part)
            if k == tries - 1 or getattr(e, "code", None) == 404:
                raise
            print(f"  retry {os.path.basename(dst)}: {e}", flush=True); time.sleep(min(30, 2 ** (k + 1)))


def _done(dest, files):
    with open(os.path.join(dest, ".complete"), "w") as fh:
        json.dump(dict(files=len(files), date=time.strftime("%Y-%m-%d %H:%M")), fh)
    print(f"ready in {dest} ({len(files)} records)", flush=True)


# ----------------------------------------------------------------------------------------------- VitalDB
def vital_track(tid, interval=1 / FS_V):
    """One wave track from the per-track CSV service, as vitaldb 1.5.8's load_trk returned it (NaN where empty)."""
    import pandas as pd
    v = pd.read_csv(f"{VITAL_API}/{tid}", na_values="-nan(ind)", dtype=np.float32).values
    if len(v) == 0:
        return np.empty(0)
    v[:, 0] /= interval; n = int(np.nanmax(v[:, 0])) + 1
    if np.isnan(v[:, 0]).any():                                          # wave track: time only on the first row
        return v[:, 1] if n == len(v) else np.take(v[:, 1], np.linspace(0, len(v) - 1, n).astype(np.int64))
    x = np.full(n, np.nan)
    for i, val in v:
        x[int(i)] = val
    return x


def _vital_case(args):
    import pandas as pd, wfdb
    case, tid, ann_csv, dest = args
    if os.path.exists(os.path.join(dest, f"{case}.atr")):
        a = wfdb.rdann(os.path.join(dest, case), "atr"); b = a.sample[np.asarray(a.symbol) == "N"]
        return case, "exists", (b[0] / FS_V, b[-1] / FS_V)
    x = vital_track(tid) if tid else np.empty(0)
    if x.size == 0:
        return case, "no signal", None
    d = np.round(np.clip(np.nan_to_num(x.astype(np.float64)), -16, 16) * GAIN).astype(np.int16)
    a = pd.read_csv(ann_csv); a = a[np.isfinite(a.time_second)].sort_values("time_second")
    lab = a.rhythm_label.astype(str).str.strip(); keep = lab.isin(AF + NON_AF); a, lab = a[keep], lab[keep]
    s = np.round(a.time_second.values * FS_V).astype(np.int64); ok = (s > 0) & (s < len(d)); s = s[ok]; af = lab.isin(AF).values[ok]
    s, iu = np.unique(s, return_index=True); af = af[iu]
    if len(s) == 0:
        return case, "no reference beats", None
    wfdb.wrsamp(case, fs=FS_V, units=["mV"], sig_name=["ECG_II"], d_signal=d[:, None], fmt=["16"], adc_gain=[GAIN], baseline=[0],
                write_dir=dest)
    chg = np.r_[True, af[1:] != af[:-1]]; samp, sym, aux = [], [], []
    for k in range(len(s)):
        if chg[k]:
            samp.append(int(s[k] - 1)); sym.append("+"); aux.append("(AFIB" if af[k] else "(N")
        samp.append(int(s[k])); sym.append("N"); aux.append("")
    wfdb.wrann(case, "atr", np.array(samp), symbol=sym, aux_note=aux, fs=FS_V, write_dir=dest)
    return case, f"{len(d) / FS_V / 3600:.2f} h", (s[0] / FS_V, s[-1] / FS_V)


def fetch_vitaldb(raw, workers=4):
    import pandas as pd
    dest = os.path.join(raw, "vitaldb"); os.makedirs(dest, exist_ok=True)
    z = _get(VITAL_ZIP, os.path.join(dest, "vitaldb-arrhythmia-1.0.0.zip"))
    lab = os.path.join(dest, "labels")
    with zipfile.ZipFile(z) as f:
        f.extractall(lab)
    meta = next(os.path.join(dp, "metadata.csv") for dp, _, fs in os.walk(lab) if "metadata.csv" in fs)
    adir = os.path.join(os.path.dirname(meta), "Annotation_Files")
    M = pd.read_csv(meta, dtype={"case_id": str, "subjectid": str})
    M[["case_id", "subjectid"]].rename(columns={"case_id": "record_id", "subjectid": "patient_id"}).to_csv(
        os.path.join(dest, "metadata.csv"), index=False)
    tf = _get(f"{VITAL_API}/trks", os.path.join(dest, "trks.csv.gz"))                # case -> track ids (served gzipped)
    T = pd.read_csv(tf, compression="gzip" if open(tf, "rb").read(2) == b"\x1f\x8b" else None)
    T = T[T.tname.str.endswith("SNUADC/ECG_II")].drop_duplicates("caseid").set_index("caseid").tid
    tasks = [(c, T.get(int(c)), os.path.join(adir, f"Annotation_file_{c}.csv"), dest) for c in M.case_id]
    print(f"[vitaldb] {len(tasks)} cases: lead II from the VitalDB per-track CSV service", flush=True)
    rows, bad = [], []
    with ThreadPoolExecutor(workers) as ex:
        for i, (c, msg, se) in enumerate(ex.map(_safe(_vital_case), tasks), 1):
            if msg != "exists":
                print(f"  {i}/{len(tasks)} case {c}: {msg}", flush=True)
            if se:
                rows.append(dict(record=c, start_s=se[0], end_s=se[1]))
            elif msg.startswith("FAILED"):
                bad.append(c)
    pd.DataFrame(rows).sort_values("record").to_csv(os.path.join(dest, "intervals.csv"), index=False)
    _finish(dest, tasks, bad)


# ----------------------------------------------------------------------------------------------- MIMIC-III AF
def _hms(v):
    """'9 days, 22:37:50', '29:59:44', '0:00:07', Excel times and dates (a time past 24 h read as 1900-01-01 hh:mm) -> s."""
    import datetime as dt
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "nan", "NaT"):
        return None
    if isinstance(v, dt.datetime):
        return 86400 * (v.toordinal() - dt.datetime(1899, 12, 31).toordinal()) + v.hour * 3600 + v.minute * 60 + v.second
    if isinstance(v, dt.time):
        return v.hour * 3600 + v.minute * 60 + v.second
    if isinstance(v, dt.timedelta):
        return v.total_seconds()
    s = str(v).strip(); days = 0
    m = re.match(r"(\d+) days?, (.*)", s)
    if m:
        days, s = int(m.group(1)), m.group(2)
    m = re.match(r"1900-01-0(\d) (\d+:\d+:\d+)", s)
    if m:
        days, s = days + int(m.group(1)), m.group(2)
    h, mi, se = (float(p) for p in s.split(":"))
    return days * 86400 + h * 3600 + mi * 60 + se


def mimic_selection(xlsx):
    """Rows of (record, subject, af, start_s, end_s) chosen by the sheet's rule; end_s None = end of the record."""
    import pandas as pd
    X = pd.read_excel(xlsx, header=None); S = X.iloc[1:].dropna(subset=[1])
    S = S[pd.to_numeric(S[0], errors="coerce").isin([0, 1]) & pd.to_numeric(S[1], errors="coerce").notna()]
    out = []
    for _, r in S.iterrows():
        subj = int(r[1]); af = int(r[0]) == 1; pref = f"p{subj:06d}-"
        files = [(str(r[c]), r[c + 2], r[c + 3]) for c in (2, 6, 10) if str(r[c]) not in ("nan", "")]
        files = [f for f in files if f[0].startswith(pref)]                 # one listed file belongs to another subject
        if af:
            for name, on, off in files:
                if _hms(on) is not None:
                    out.append((name, subj, True, _hms(on), _hms(off))); break
        else:
            out += [(name, subj, False, 0.0, None) for name, _, _ in files]
    return out


def _dat(url, local, sg):
    """A segment's .dat, fetched unless a copy of the size its header implies is already there."""
    import wfdb
    h = wfdb.rdheader(os.path.join(local, sg)); bps = {"80": 1, "16": 2, "212": 1.5, "310": 4 / 3, "311": 4 / 3}
    want = int(np.ceil(h.sig_len * h.n_sig * bps.get(str(h.fmt[0]), 1))) if h.fmt else None
    f = os.path.join(local, sg + ".dat")
    if os.path.exists(f) and (want is None or os.path.getsize(f) >= want):
        return f
    _get(f"{url}/{sg}.dat", f)
    if want is not None and os.path.getsize(f) < want:
        raise IOError(f"{sg}.dat holds {os.path.getsize(f)} bytes, its header needs {want}")
    return f


def _mimic_rec(args):
    import h5py, wfdb, pandas as pd
    name, subj, af, s0, s1, dest, dl = args
    rd = os.path.join(dest, "record_" + name); ivj = os.path.join(rd, "interval.json")
    if os.path.exists(ivj):
        with open(ivj) as fh:
            return name, json.load(fh)
    pid = f"p{subj:06d}"; url = f"{MIMIC_URL}/{pid[:3]}/{pid}"                  # e.g. .../mimic3wdb-matched/1.0/p00/p000608
    local = os.path.join(dl, pid); os.makedirs(local, exist_ok=True)
    master = _get(f"{url}/{name}.hea", os.path.join(local, name + ".hea"))
    with open(master) as fh:
        segs = [l.split()[0] for l in fh.read().splitlines()[1:] if l.strip() and not l.startswith("#")]
    segs = [s for s in segs if s != "~"]                                       # "~": a gap between segments
    have = lambda f: os.path.exists(os.path.join(local, f)) or _get(f"{url}/{f}", os.path.join(local, f))
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(have, [s + ".hea" for s in segs]))
        list(ex.map(lambda sg: _dat(url, local, sg), [s for s in segs if not s.endswith("_layout")]))
    with open(master) as fh:
        L = [l for l in fh.read().splitlines() if l.strip() and not l.startswith("#")]
    parts = []
    for l in L[1:]:                                                            # each segment, or "~" for a gap
        sg, n = l.split()[0], int(l.split()[1]); x = np.zeros(n, np.float32)
        if sg != "~" and os.path.exists(os.path.join(local, sg + ".dat")) and "II" in wfdb.rdheader(os.path.join(local, sg)).sig_name:
            r = wfdb.rdrecord(os.path.join(local, sg), channel_names=["II"]); y = r.p_signal[:, 0].astype(np.float32)
            y = y / 1000.0 if r.units[0].lower() in ("uv", "\u00b5v") else y; x[:len(y)] = np.nan_to_num(y[:n])
        parts.append(x)
    x = np.concatenate(parts); fs = 125.0; n = len(x)
    if not (x != 0).any():
        return name, "no lead II"
    e = n / fs if s1 is None else min(s1, n / fs)
    os.makedirs(rd, exist_ok=True)
    with h5py.File(os.path.join(rd, name + "_ecg_00.h5"), "w") as h:
        h.create_dataset("ecg", data=x[:, None], compression="gzip")
    lab = pd.DataFrame(dict(start_file_index=[0] * af, start_qrs_index=[int(round(s0 * fs))] * af,
                            end_file_index=[0] * af, end_qrs_index=[int(round(e * fs))] * af))
    lab.to_csv(os.path.join(rd, name + "_ecg_labels.csv"), index=False)
    out = dict(record=name, start_s=s0, end_s=e, fs=fs, hours=n / fs / 3600)
    with open(ivj, "w") as fh:                                             # written last: marks the record complete
        json.dump(out, fh)
    return name, out


def fetch_mimicaf(raw, workers=2):                         # 2 records x 2 files at a time: PhysioNet throttles more
    import pandas as pd
    dest = os.path.join(raw, "mimicaf"); dl = os.path.join(raw, "_mimic_dl"); os.makedirs(dest, exist_ok=True)
    xlsx = _get(BASHAR, os.path.join(dest, "Annotations_MIMIC_III_batch1.xlsx"))
    sel = mimic_selection(xlsx)
    print(f"[mimicaf] {len(set(s[1] for s in sel))} subjects, {len(sel)} records "
          f"({sum(s[2] for s in sel)} AF): lead II from PhysioNet {MIMIC} 1.0", flush=True)
    pd.DataFrame([dict(record_id="record_" + s[0], patient_id=s[1]) for s in sel]).to_csv(os.path.join(dest, "metadata.csv"), index=False)
    rows, bad = [], []
    with ThreadPoolExecutor(workers) as ex:
        for name, r in ex.map(_safe(_mimic_rec), [(*s, dest, dl) for s in sel]):
            print(f"  {name}: {r if isinstance(r, str) else '%.1f h' % r['hours']}", flush=True)
            if isinstance(r, dict):
                rows.append(r)
            elif r.startswith("FAILED"):
                bad.append(name)
    iv = pd.DataFrame(rows); iv["record"] = "record_" + iv["record"].astype(str)
    iv[["record", "start_s", "end_s"]].sort_values("record").to_csv(os.path.join(dest, "intervals.csv"), index=False)
    if not bad:
        shutil.rmtree(dl, ignore_errors=True)
    _finish(dest, sel, bad)


def _safe(f):
    """One failed record is reported, not fatal: the rest go on, and a rerun fetches only what is missing."""
    def g(a):
        try:
            return f(a)
        except Exception as e:
            return (a[0], f"FAILED {e!r}") + ((None,) if f is _vital_case else ())
    return g


def _finish(dest, files, bad):
    if bad:
        sys.exit(f"{len(bad)} record(s) failed: {' '.join(map(str, bad))}. Run the same command again to fetch the rest.")
    _done(dest, files)


FETCH = {"vitaldb": fetch_vitaldb, "mimicaf": fetch_mimicaf}
SOURCES = {"vitaldb": "labels PhysioNet vitaldb-arrhythmia 1.0.0; lead II from the VitalDB per-track CSV service (482 cases)",
           "mimicaf": "labels Bashar et al. (UConn); lead II from PhysioNet mimic3wdb-matched 1.0 (45 subjects)"}


if __name__ == "__main__":
    raw = "data/raw"
    for db in sys.argv[1:] or list(FETCH):
        FETCH[db](raw)
