# af_tenhz: atrial fibrillation detection from a 10 Hz min-max ECG

A sparse logistic ensemble on rhythm and morphology features of a 10 Hz min-max representation of one ECG lead, with
a per-recording senior stage (density-valley recalibration, two-state HMM, noise and heart-rate overrides). Trained on
MITDB only and tested on seven external AF databases, sinus rhythm (NSRDB), noise stress (NSTDB) and short strips (CinC 2017).
QRS detection uses the bundled TiTen / MinEl / Fusion detectors from [tenhz-qrs](https://github.com/titusnkumara/tenhz-qrs).

The workflow is **clone → install → download → reproduce**, and then **build your own model**.

## 1. Install

```bash
git clone <this repository> af_tenhz_python && cd af_tenhz_python
python3.12 -m venv .venv && source .venv/bin/activate          # Python 3.10-3.12 for everything; 3.13 for the core only
pip install -r requirements.txt                                # core pipeline
pip install -r requirements-arnet.txt                          # competitors (TensorFlow 2.16, neurokit2), Python <= 3.12
git clone -b release https://github.com/aim-lab/AFtoolkit       # pretrained ArNetECG / ArNet2, inside this folder
python tests/test_synthetic.py                                 # 1-minute end-to-end check on synthetic data
```

`requirements-arnet.txt` pins numpy 1.26 (TensorFlow 2.16 needs numpy < 2); the core pipeline gives identical results with
numpy 1.26 and 2.x. Without the competitor requirements everything except the ArNet columns still runs.

### Fresh Linux server (with or without an NVIDIA GPU)

Everything below was needed on a fresh Ubuntu 24.04 cloud image; `python reproduce.py --check` tests each point and prints the fix.

```bash
sudo apt update && sudo apt install -y python3.12-venv git          # images often ship python3 without venv/pip
git clone <this repository> af_tenhz_python && cd af_tenhz_python
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-arnet.txt
git clone -b release https://github.com/aim-lab/AFtoolkit

# NVIDIA GPU only: driver first (reboot needed), then the CUDA build of TensorFlow
ubuntu-drivers list --gpgpu                                         # pick the newest *-server driver
sudo apt install -y nvidia-driver-<ver>-server nvidia-utils-<ver>-server && sudo reboot
python -m pip install "tensorflow[and-cuda]==2.16.2" "numpy==1.26.4"
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"   # must list GPU:0

python reproduce.py --check                                         # preflight only
python download.py && python reproduce.py --package                 # results/paper_results.zip to copy back
```

Notes. `workers: 0` uses all cores but one; reproduce.py sets one BLAS/OpenMP/numba thread per worker and four TensorFlow
intra-op threads, so set `workers` lower if the machine is shared. Moving a venv to another folder breaks its `bin/` scripts
(`pip` points to the old path): recreate it or use `python -m pip`. Without a GPU the competitor step takes 1-2 h. There
is often no `zip` binary on servers; `--package` uses Python's zipfile. Copy results back with
`scp user@host:af_tenhz_python/results/paper_results.zip .`. Disk: about 60 GB of raw data plus 55 GB of converted store.

## 2. Download the databases

```bash
python download.py --list        # sources and sizes
python download.py               # everything: ~56 GB of archives (Lithuania ECG alone is 28 GB)
python download.py --db mitdb afdb ltaf   # or a subset
```

Six downloads run concurrently (`--jobs`), large files use four byte-range connections each (`--conns`), interrupted
downloads resume, and every file is checked against its size and published checksum before extraction into
`data/raw/<db>/`. Archives are deleted after extraction (`--keep-archives` to keep them). Rerun the same command after
any failure; finished databases are skipped. Disk: about 60 GB for `data/raw` plus about 55 GB for the converted store.

| key | database | source |
|---|---|---|
| mitdb | MIT-BIH Arrhythmia (training) | PhysioNet, one ZIP (AWS open-data mirror) |
| afdb, ltaf, nsrdb, shdb | MIT-BIH AF, Long-Term AF, Normal Sinus Rhythm, SHDB-AF | PhysioNet ZIPs |
| nstdb | MIT-BIH Noise Stress Test | PhysioNet ZIP |
| cinc2017 | PhysioNet/CinC Challenge 2017 training set | PhysioNet (training2017.zip, REFERENCE-v3.csv) |
| iridia | IRIDIA-AF | Zenodo 10.5281/zenodo.8405941 |
| lithuania | Lithuanian long-term ECG/PPG cohort (ECG files only) | Zenodo 10.5281/zenodo.23921320 |
| sph, sphdb | Shandong Provincial Hospital databases | Mendeley Data 10.17632/65wxym9w9w.1, 10.17632/z5sh7pwypd.2 |

Each database has its own licence and citation; see its landing page.

## 3. Reproduce the paper

```bash
python reproduce.py
```

This ingests the raw files into a unified binary store (`data/store`), detects QRS complexes and computes features
(cached in `data/cache`), trains the 10 seeds of the paper model (`results/paper/seedNN/model.pkl`), runs ArNetECG and
ArNet2 (`results/competitors/`), and writes every table and figure to `results/paper/tables`, `results/paper/figures` and
`results/paper/report.md`. Finished steps are reused, so an interrupted run continues where it stopped.

| output | content |
|---|---|
| table_S1_databases | records, patients, hours, stored rate, labelled and AF windows |
| table_S2_cross_database | our Se, Sp, PPV, F1 (mean ± SD of 10 seeds), patient-level 95% CI, AUC |
| table_1_vs_arnet, fig2 | ours vs ArNetECG and ArNet2 per database under the same labels, record-bootstrap differences, equal-weight, developer-independent and pooled means |
| table_3_error_decomposition | threshold, record and ranking loss; share recovered by recalibration |
| table_S3_ablation | senior-stage components removed one at a time |
| figS4_ensemble_size | F1 against the number of juniors |
| figS3_nstdb | specificity by signal-to-noise ratio |
| figS5_error_concentration, figS6_feature_contributions | where errors sit; what drives the logit |
| table_S4_burden_error | per-recording AF-burden error, Wilcoxon tests, wins/ties/losses |
| table_2_lithuania_30s | Lithuanian cohort, all models on one 30 s epoch grid |
| table_cinc2017 | CinC strips holding at least one 64-beat window, ours vs ArNet |
| table_S6_benchmark_subsets, fig4 | every subset of the AF databases: which model wins by equal-weight mean F1 |
| fig5_record_errors, fig5_fragility, fig5 | per-recording errors of ours vs ArNetECG; database gaps as recordings are removed |
| fig6_recordings, fig6 | recordings where the two models reach opposite verdicts |
| table_4_review, table_S7_review_flagged, fig7 | simulated human review: strips confirmed per recording, triage, flagged positives |
| table_5_training_data | leave-one-database-out retraining on 6/24/96 h pools from the other databases |

Rough timings on a 10-core laptop: conversion 6 min, detection and features 4 min, 10 seeds 4 min, tables 5 min, review
[T] min, training-data experiment [T] min (`--skip-datasize` to omit); the competitor step takes 1–2 h (ArNetECG on 6,700 h of IRIDIA-AF dominates). Options: `--skip-competitors`,
`--competitor-python /path/to/python` (a second venv with TensorFlow), `--allow-missing` (skip databases not downloaded).

## 4. Build your own model

```bash
python build_model.py --name afdb_ltaf --train afdb ltaf --test mitdb shdb sph sphdb iridia nsrdb
python build_model.py --name small --juniors 30 --seeds 1 2 3
python build_model.py --name minel --detector minel
python build_model.py --name custom --set ensemble.bag=[6,10] senior.hmm=[0.99,0.96]
python build_model.py --config configs/example_custom.yaml
python build_model.py --list                       # configured databases and whether they are downloaded
```

`build_model.py` starts from `configs/paper.yaml`, applies your overrides, converts any database not yet in the store,
detects and extracts features only where the cache for that database and detector setting is missing, trains one ensemble
per seed and scores every test database. Results go to `results/<name>/`: `summary.csv` (mean ± SD over seeds,
patient-level 95% CI), `per_seed.csv`, `per_record.csv`, `predictions/<db>.npz` (per-window probability and decision of
each seed) and the models. The cache key covers the detector, its settings, the window length and the feature version,
so changing the ensemble or the senior stage reuses the features, while changing the detector or `windows.beats`
recomputes them.

**Adding a database:** give it an entry under `databases:` with a reader (`fmt: wfdb` for PhysioNet-style
records with `.atr` rhythm marks and `.qrs`/`.atr` beats; also `sph`, `iridia`, `lithuania`, `cinc`) and put the files in
`data/raw/<key>/`. A new format needs one loader in `afpipe/data.py` returning signal, rate, reference beats with AF
flags (or AF episodes). **Adding a detector:** `detectors: {mine: {kind: external, module: mypkg.qrs, function: detect,
input: native}}`, where the function takes `(ecg_float64, fs)` and returns sample indices.

## 5. Configuration (`configs/paper.yaml`)

| key | meaning |
|---|---|
| `detector`, `detectors` | QRS detector and its settings |
| `sparse` | 10 Hz min-max representation (band, chunk length, polarity correction) |
| `windows.beats` | RR intervals per window (64) |
| `train`, `test`, `seeds` | training and test databases; one model per seed |
| `ensemble` | number of juniors, features per junior, windows per junior, CV folds |
| `senior` | KDE bandwidth and prominence, HMM stay probabilities, heart-rate bounds, noise override |
| `eval` | bootstrap settings |

## Notes on the protocol

* Labels: a 64-beat window is AF if more than half of its reference beats are AF or AFL; for databases annotated by episodes
  (IRIDIA-AF, CinC) if more than half of its detected beats lie in an AF episode. Windows without reference beats are
  excluded. Every labelled window is scored; no window is removed for noise.
* SPH: `afdata4` is a sample-for-sample copy of `afdata` and is excluded.
* CinC 2017: a recording is AF if its label is `A`; the `Other` and noisy classes count as non-AF.
* ArNetECG and ArNet2 return a constant for a recording that has a single window (they need neighbouring windows), so
  such recordings are fed that window twice; on CinC every window is fed as a duplicated pair.
* ArNet2 is fed Pan-Tompkins beats (neurokit2 `pantompkins1985`); its numbers therefore differ slightly from runs that use
  other beat sources.
* Training is deterministic for a given seed list. Python 3.13 / numpy 2.5 and Python 3.11 / numpy 1.26 gave identical
  models and per-record decisions in our tests.
