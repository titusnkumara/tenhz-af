# tenhz-af: atrial fibrillation detection from a 10 Hz min-max ECG

A minimal atrial fibrillation (AF) detector: one ECG lead read as its minimum and maximum every 200 ms (10 Hz),
20 hand-made features per 64-beat window and about 600 parameters in all. It was trained once, on 24 h of MITDB,
in about 15 s on a laptop.

> **To detect AF, use v2.2** ([`v2/`](v2/), [model card](v2/MODEL_CARD.md)): the same method with 89 stored numbers,
> every one fitted on MITDB alone, with no operating point tuned on other data. On two databases no model had seen it
> scores F1 97.74% (VitalDB) and 98.64% (MIMIC-III AF), matching or exceeding four released deep networks. Both
> databases are open (no account) and rebuild with
> `python download.py --db vitaldb mimicaf && python -m v2.reproduce vitaldb mimicaf`.
>
> ![v2.2 against v1 and four released networks](docs/figures/v2_comparison.png)
>
> ```python
> from v2 import detect
> out = detect(ecg_mv, fs)      # out["af"] per 64-beat window, out["t_start"], out["t_end"], out["af_burden"]
> ```
>
> The rest of this README is the model of the paper (v1), kept unchanged so the paper can be reproduced.

## How well it works

Seven external AF databases (435 recordings, 18,191 h), no retraining. Mean F1 94.02%, the highest of the five models.

| F1 (%) | AFDB | LTAFDB | SHDB-AF | SPH | SPHDB | IRIDIA-AF | Lithuania | mean of 7 | pooled |
|---|---|---|---|---|---|---|---|---|---|
| **this detector** (10 Hz, ~600 parameters, 24 h training) | 97.01 | 97.19 | 86.84 | 99.81 | 91.42 | 95.48 | 90.39 | 94.02 | 93.86 |
| this detector without noise tempering | 97.05 | 96.97 | 86.85 | 94.12 | 91.22 | 95.42 | 88.99 | 92.95 | 93.49 |
| [ArNetECG](https://doi.org/10.1109/JBHI.2024.3404877) (raw ECG, 200 Hz) | 91.85 | 96.00 | 93.09 | 99.33 | 96.18 | 87.42 | 88.32 | 93.17 | 90.95 |
| [ArNet2](https://doi.org/10.1038/s41746-023-00791-1) (RR intervals) | 97.03 | 97.44 | 92.96 | 94.80 | 93.77 | 96.02 | 52.87 | 89.27 | 86.38 |
| [ECGFounder](https://doi.org/10.1056/AIoa2401033) (foundation model, 500 Hz) | 95.23 | 95.09 | 81.85 | 94.22 | 97.96 | 89.52 | 63.41 | 88.18 | 84.37 |
| [Net1D](https://github.com/hsd1503/resnet1d) (trained on CinC 2017, 300 Hz) | 86.36 | 94.38 | 87.79 | 93.21 | 85.07 | 92.20 | 82.68 | 88.81 | 90.02 |

![Cross-database F1](docs/figures/fig2_cross_database_f1.png)

## What the comparison shows

**The winner depends on the databases you test on.** Over all 127 subsets of the seven databases, each of the three
leading models comes first in some.

![Benchmark dependence](docs/figures/fig4_benchmark_dependence.png)

**Database-level gaps rest on a few patients.** Removing a handful of recordings erases most gaps, in both directions.

![Patient-level disagreement](docs/figures/fig5_patient_disagreement.png)

**A reviewer's few strips move the ceiling.** Confirming 5 random strips per recording raises mean F1 from 94.02% to 95.67%.

![Simulated human review](docs/figures/fig7_human_review.png)

Paper: *Chasing an illusion: cross-database performance does not show that deep learning detects atrial fibrillation
better* (in preparation). Caveats, head-to-head tests and references: [Details](#details).

The workflow is **clone → install → download → reproduce**, and then **build your own model**.

## 1. Install

```bash
git clone https://github.com/titusnkumara/tenhz-af && cd tenhz-af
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
git clone https://github.com/titusnkumara/tenhz-af && cd tenhz-af
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-arnet.txt
git clone -b release https://github.com/aim-lab/AFtoolkit

# NVIDIA GPU only: driver first (reboot needed), then the CUDA build of TensorFlow
ubuntu-drivers list --gpgpu                                         # pick the newest *-server driver
sudo apt install -y nvidia-driver-<ver>-server nvidia-utils-<ver>-server && sudo reboot
python -m pip install "tensorflow[and-cuda]==2.16.2" "numpy==1.26.4"
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"   # must list GPU:0

python reproduce.py --check                                         # preflight only
python download.py                                                  # SPH/SPHDB: see section 2 if 403
python reproduce.py --package                                       # results/paper_results.zip to copy back
```

## 2. Download the databases

```bash
python download.py --list        # sources and sizes
python download.py               # everything: ~56 GB of archives (Lithuania ECG alone is 28 GB)
python download.py --db mitdb afdb ltaf   # or a subset
```

Rerun the same command after any failure; downloads resume and every file is checked against its published checksum.

**SPH or SPHDB fails with HTTP 403?** Mendeley blocks some servers. Download the zip in a browser
([SPH](https://data.mendeley.com/datasets/65wxym9w9w/1), [SPHDB](https://data.mendeley.com/datasets/z5sh7pwypd/2)),
copy it over, and run `python download.py --db sph --import SPH_DATA.zip` (same for `sphdb`). Files are checked as for a download.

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
python reproduce.py                                                        # our model, ArNetECG, ArNet2
python tools/pytorch_competitors/run_all.py                                # ECGFounder, Net1D (GPU advisable)
python reproduce.py --config configs/paper_4nets.yaml --skip-competitors   # all tables and figures
python tools/compare_tables.py docs/tables results/paper/tables           # check against the published tables
```

Small differences (a few hundredths in some cells) are expected between GPU and CPU runs; conclusions do not change.
An interrupted run continues where it stopped. Outputs go to `results/paper/` ([list](#outputs)); details of the second
step: `tools/pytorch_competitors/README.md`.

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
each seed) and the models. The cache key covers the detector, its settings, the window length, the feature version and the noise-estimate coefficients,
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
| `keep_signals` | `true` (default): raw files are converted once to a signal store (~50 GB) that later stages read; `false`: each worker converts a record in memory and extracts its features directly (no store, about 6x faster on a laptop, bit-identical features; the ArNet comparison and S1 Fig convert again on demand). Per database: `databases.<db>.keep_signals`; `ingest_workers` caps simultaneous conversions of that database |
| `detector`, `detectors` | QRS detector and its settings |
| `sparse` | 10 Hz min-max representation (band, chunk length, polarity correction) |
| `windows.beats` | RR intervals per window (64) |
| `train`, `test`, `seeds` | training and test databases; one model per seed |
| `ensemble` | number of juniors, features per junior, windows per junior, CV folds |
| `senior` | KDE bandwidth and prominence, HMM stay probabilities, heart-rate bounds, noise override, noise tempering (`temper: {below_db: 3, alpha: 0}`; `null` turns it off) |
| `eval` | bootstrap: `n_boot` resamples of patients (recordings where no patient id exists) with `seed`, drawn once per database and shared by every model and table (2000, 7) |

## Details

### Results

* Noise tempering was added after a first evaluation on the test databases, so it is not pre-specified; every result is
  also reported without it (second row of the table). Switching it off hands the seven-database mean back to ArNetECG
  (93.17% vs 92.95%).
* Specificity 99.25% on 18 day-long sinus-rhythm recordings (NSRDB). Every labelled window is scored under identical
  labels; ours is the mean of 10 seeds. SHDB-AF was assembled by the developers of ArNetECG and ArNet2.
* Subsets: this detector ranks first in 47%, ArNet2 in 27%, ArNetECG in 23%, ECGFounder in 3%, Net1D in none. With three
  or fewer databases any of the three leading models can show a 3–5-point lead.
* Patients: removing six of 23 AFDB recordings all but erases ArNetECG's deficit there (0.05 points); removing four of 20
  SPHDB recordings erases ours. After six removals the SHDB-AF gap shrinks from −6.2 to −1.3 points, while on IRIDIA-AF
  this detector still leads by 5.8.
* Review: 96.71% with 20 strips. On the Lithuanian cohort, reviewing the recordings flagged as AF raises F1 from 90.39% to
  95.75% and cuts AF-burden error from 2.80 to 0.96 percentage points.

**Head to head** (patient-bootstrap 95% CI of the F1 difference excludes zero):

| | vs ArNetECG | vs ArNet2 |
|---|---|---|
| this detector significantly better | AFDB (+5.16), SPH (+0.48), IRIDIA-AF (+8.06) | SPH (+5.01), Lithuania (+37.50) |
| no significant difference | LTAFDB, Lithuania | AFDB, LTAFDB, SPHDB, IRIDIA-AF |
| this detector significantly worse | SHDB-AF (−6.25), SPHDB (−4.74) | SHDB-AF (−6.12) |

Against ECGFounder and Net1D this detector is never significantly worse: better than ECGFounder on LTAFDB, SPH, IRIDIA-AF
and Lithuania, better than Net1D on AFDB, LTAFDB, SPH, IRIDIA-AF and Lithuania, and indistinguishable elsewhere.
Confidence intervals and specificity on NSRDB and NSTDB: [docs/tables/table_1_vs_arnet.csv](docs/tables/table_1_vs_arnet.csv).

### Networks compared

Each runs with the weights and decision rule released by its developers, unchanged. ArNetECG and ArNet2 come from
[AFtoolkit](https://github.com/aim-lab/AFtoolkit); ECGFounder and Net1D run with
[tools/pytorch_competitors](tools/pytorch_competitors/README.md).

* ArNetECG, published as RawECGNet: Ben-Moshe N, Tsutsui K, Biton Brimer S, Zvuloni E, Sörnmo L, Behar JA. RawECGNet: deep
  learning generalization for atrial fibrillation detection from the raw ECG. *IEEE J Biomed Health Inform.*
  2024;28(9):5180–5188. [doi:10.1109/JBHI.2024.3404877](https://doi.org/10.1109/JBHI.2024.3404877)
* ArNet2: Biton S, et al. Generalizable and robust deep learning algorithm for atrial fibrillation diagnosis across
  geography, ages and sexes. *npj Digit Med.* 2023;6:44.
  [doi:10.1038/s41746-023-00791-1](https://doi.org/10.1038/s41746-023-00791-1)
* ECGFounder: Li J, Aguirre AD, Junior VM, Jin J, Liu C, Zhong L, et al. An electrocardiogram foundation model built on
  over 10 million recordings. *NEJM AI.* 2025;2(7). [doi:10.1056/AIoa2401033](https://doi.org/10.1056/AIoa2401033)
* Net1D: Hong S. resnet1d, with a Net1D trained on the PhysioNet/CinC Challenge 2017 data [software].
  https://github.com/hsd1503/resnet1d (CinC 2017 is its training data, so its CinC score is not an external test)

### v2.2

v2.2 is one logistic unit on five RR-interval features, plus pre-QRS timing evidence and a noise ramp. Every fitted
number comes from MITDB (24 h), the noise-related ones from MITDB with added noise recordings. v2.1 also had an offset
and four link constants chosen on the development databases; v2.2 removes them. They were worth 0.58 F1 points on the
seven development databases and nothing on the two unseen ones (VitalDB +0.57 without them, MIMIC-III AF -0.21). The
four networks were trained on up to 51,386 h. See the [model card](v2/MODEL_CARD.md);
`TENHZ_AF_V2_MODEL=v2/model_v2.1.json` runs v2.1 exactly as released.

The two unseen databases are rebuilt from their public sources by `download.py --db vitaldb mimicaf`
([`afpipe/unseen.py`](afpipe/unseen.py); VitalDB about 10 min, MIMIC-III AF a few hours because PhysioNet throttles
long transfers; 10 GB). `python -m v2.reproduce vitaldb mimicaf` scores v2.2 in minutes, and
[`v2/compare_unseen.py`](v2/compare_unseen.py) scores v1 and the four networks under the same rules and rewrites
[`v2/comparison.csv`](v2/comparison.csv), from which `python -m v2.figure` draws the figure above.

- Rules fixed before scoring: VitalDB reference beats are those labelled AFIB/AFL (AF) or a non-AF rhythm (Noise,
  Unclassifiable and unlabelled beats are not reference beats). MIMIC-III AF uses Bashar et al.'s AF onset/offset sheet
  (for AF subjects, the waveform holding the onset, scored from onset to offset). Every model runs on the whole
  recording, only windows inside the annotated interval are scored, and F1 is pooled over windows.
- **MIMIC-III AF** rebuilds exactly as it was first scored on 4 Dec 2026: v2.1 98.85, v1 98.00, every network within 0.1.
- **VitalDB** was first scored at 98.13 for v2.1 (4 Dec 2026). Its ECG comes from VitalDB's per-track CSV service, whose
  signals now end 10-25 samples earlier; the labels rebuild exactly, but a few 64-beat windows move (459 of 481 cases score
  as before; cases 387 and 746 hold most of the difference), so v2.1 now scores 97.17. The networks move by 0.06 or less.
  The figure and tables show the rebuilt values.

### Running

`workers: 0` uses all cores but one; reproduce.py sets one BLAS/OpenMP/numba thread per worker and four TensorFlow
intra-op threads, so set `workers` lower if the machine is shared. Moving a venv to another folder breaks its `bin/` scripts
(`pip` points to the old path): recreate it or use `python -m pip`. Without a GPU the competitor step takes 1-2 h. There
is often no `zip` binary on servers; `--package` uses Python's zipfile. Copy results back with
`scp user@host:tenhz-af/results/paper_results.zip .`. Disk: about 60 GB of raw data plus 55 GB of converted store.

Six downloads run concurrently (`--jobs`), large files use four byte-range connections each (`--conns`), interrupted
downloads resume, and every file is checked against its size and published checksum before extraction into
`data/raw/<db>/`. Archives are deleted after extraction (`--keep-archives` to keep them). Rerun the same command after
any failure; finished databases are skipped. Disk: about 60 GB for `data/raw` plus about 55 GB for the converted store.

`reproduce.py` ingests the raw files into a unified binary store (`data/store`), detects QRS complexes and computes features
(cached in `data/cache`), trains the 10 seeds of the paper model (`results/paper/seedNN/model.pkl`), runs ArNetECG and
ArNet2 (`results/competitors/`), and writes every table and figure to `results/paper/tables`, `results/paper/figures` and
`results/paper/report.md`. Finished steps are reused, so an interrupted run continues where it stopped.

Rough timings on a 10-core laptop: conversion 6 min, detection and features 4 min, 10 seeds 4 min, tables and the simulated review
5.5 min together, training-data experiment 36 min on 8 workers (`--skip-datasize` to omit); the competitor step takes 1–2 h (ArNetECG on 6,700 h of IRIDIA-AF dominates). Options: `--skip-competitors`,
`--competitor-python /path/to/python` (a second venv with TensorFlow), `--allow-missing` (skip databases not downloaded).

### Outputs

| output | content |
|---|---|
| table_S1_databases | records, patients, hours, stored rate, labelled and AF windows |
| table_S2_cross_database | our Se, Sp, PPV, F1 (mean ± SD of 10 seeds), patient-level 95% CI, AUC |
| table_1_vs_arnet, fig2 | ours vs each competitor network (config key `competitors`) per database under the same labels, patient-bootstrap differences, equal-weight, developer-independent and pooled means |
| table_S10_sampling_uncertainty | patient-bootstrap F1 and 95% CI of every model per database and for the means; paired differences of means; share of resamples with the highest mean |
| table_3_error_decomposition | threshold, record and ranking loss; share recovered by recalibration |
| table_S3_ablation | senior-stage components removed one at a time, including noise tempering |
| figS4_ensemble_size | F1 against the number of juniors |
| figS3_nstdb | specificity by signal-to-noise ratio |
| figS5_error_concentration, figS6_feature_contributions | where errors sit; what drives the logit |
| table_S4_burden_error | per-recording AF-burden error, Wilcoxon tests, wins/ties/losses |
| table_2_lithuania_30s | Lithuanian cohort, all models on one 30 s epoch grid |
| table_cinc2017 | CinC strips holding at least one 64-beat window, ours vs the networks |
| table_S6_benchmark_subsets, fig4 | every subset of the AF databases: which model wins by equal-weight mean F1 |
| fig5_record_errors, fig5_fragility, fig5 | per-recording errors of ours vs ArNetECG; database gaps as recordings are removed |
| fig6_recordings, fig6 | recordings where the two models reach opposite verdicts |
| table_S9_home_ground | home-ground index A/(A+D): when both AIM Lab networks dispute our call, how often the reference sides with them |
| table_4_review, table_S7_review_flagged, fig7 | simulated human review: strips confirmed per recording, triage, flagged positives |
| table_5_training_data | leave-one-database-out retraining on 6/24/96 h pools from the other databases |

### Protocol

* Labels: a 64-beat window is AF if more than half of its reference beats are AF or AFL; for databases annotated by episodes
  (IRIDIA-AF, CinC) if more than half of its detected beats lie in an AF episode. Windows without reference beats are
  excluded. Every labelled window is scored; no window is removed for noise.
* SPH: `afdata4` is a sample-for-sample copy of `afdata` and is excluded.
* CinC 2017: a recording is AF if its label is `A`; the `Other` and noisy classes count as non-AF.
* The paper's tables use all four networks: `configs/paper_4nets.yaml` (the default `configs/paper.yaml` uses ArNetECG and
  ArNet2, which `reproduce.py` runs itself; ECGFounder and Net1D outputs come from `tools/pytorch_competitors/run_all.py`;
  see section 3).
* ArNetECG and ArNet2 return a constant for a recording that has a single window (they need neighbouring windows), so
  such recordings are fed that window twice; on CinC every window is fed as a duplicated pair.
* ArNet2 is fed Pan-Tompkins beats (neurokit2 `pantompkins1985`); its numbers therefore differ slightly from runs that use
  other beat sources.
* Operating range: the detector needs 64 beats, so it is built for continuous recordings. Of the 8,528 CinC 2017
  strips, 787 hold a 64-beat window (F1 77.30%, 78.15% without noise tempering; ArNetECG 83.97%, ArNet2 77.70%, ECGFounder 48.11%, Net1D 73.41% on its own
  training data). On
  NSTDB, specificity is 100% down to 12 dB, 69.2% at 6 dB, 79.5% at 0 dB and 100% at −6 dB (91.11% overall; without
  noise tempering 48.2% at 0 dB and 82.72% overall). The drop at 6 dB is where the 10 Hz QRS detector itself starts to
  miss and invent beats; with reference beats the same models keep 100% at every level.
* Noise tempering: a 10-parameter regression on the 10 Hz stream estimates each window's signal-to-noise ratio
  (`afpipe/noise.py`); below 3 dB a window's probability is set to 0.5 before the HMM, so it takes the state of its
  neighbours instead of being forced to either class. It was designed after a first evaluation on the test databases,
  in response to NSTDB, and chosen among three variants on them, so it is not a pre-specified result; every summary is
  also reported without it. The estimate is fitted per QRS detector on MITDB (without 118/119) plus NSTDB noise:
  `python tools/train_guard.py --detector <name>` writes `configs/guard_<name>.csv` (TiTen, MinEl and Fusion are
  included). A run with tempering on stops if the file for its detector is missing.
* Training is deterministic for a given seed list. Python 3.13 / numpy 2.5 and Python 3.11 / numpy 1.26 gave identical
  models and per-record decisions in our tests.
