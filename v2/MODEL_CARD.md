# tenhz-af v2.2: model card

A single-lead atrial fibrillation (AF) detector that reads the ECG through a 10 Hz min-max representation.
It is a later, smaller version of the model in the paper (v1, `afpipe/`, reproduced by `reproduce.py`).
v1 stays in the repository unchanged so the paper can be reproduced; **v2.2 is the one to use.**

```python
from v2 import detect
out = detect(ecg_mv, fs)        # one lead, millivolts, fs in Hz
out["af"], out["t_start"], out["t_end"], out["af_burden"]
```
```
python -m v2 path/to/record --out windows.csv        # WFDB record; or .npy/.csv with --fs
python -m v2.reproduce                                # development results below, from the raw databases (download.py)
python download.py --db vitaldb mimicaf && python -m v2.reproduce vitaldb mimicaf   # the two unseen databases
python -m v2.compare_unseen --update-table && python -m v2.figure                     # v1 and the networks on them
python -m v2.fit_timing --check                       # refits the timing evidence on MITDB with added noise
python tests/test_v2.py
TENHZ_AF_V2_MODEL=v2/model_v2.1.json python -m v2.reproduce   # v2.1 exactly as released
```

## What it does

| step | v1 (paper) | v2.2 |
|---|---|---|
| beats | TiTen on the 10 Hz min-max stream of the 8-25 Hz band-passed ECG | same |
| rhythm evidence per 64-beat window | about 87 sparse logistic regressions on 20 hand-made features | one logistic unit on 5 RR-interval features |
| extra evidence | none | how steady the timing of the most negative pre-QRS stream point is, and how large the pre-QRS activity is |
| noise | windows below 3 dB of the 10 Hz noise estimate give no evidence | all AF evidence scaled by the same noise estimate (0 at 3.75 dB, full at 12 dB) |
| per recording | density-valley recalibration, 2-state HMM, heart-rate and noise overrides | same |
| stored numbers in use | about 600 | 89 |

## What it learned, and from where

**Every fitted number comes from MITDB (48 recordings, 24 h).**

| part | fitted on |
|---|---|
| rhythm unit (5 weights, bias, feature scaling) | MITDB, 13,279 windows (8 grids), balanced classes |
| 10 Hz noise estimate (`guard_titen.csv`, 34 numbers) | MITDB with added noise: 46 recordings x 8 noisy copies |
| noise ramp (2 numbers) | MITDB with added noise |
| timing evidence (logistic on two timing measures, 7 numbers) | MITDB with added noise, 12,537 windows (`python -m v2.fit_timing`) |
| HMM stay probabilities (0.99, 0.95) | consecutive MITDB windows |
| operating point | none: the rhythm unit's log-odds are used as they are, and each recording's density valley sets its cut |

"Added noise" means excerpts of the three noise-only recordings of the MIT-BIH Noise Stress Test Database (baseline
wander, electrode motion, muscle), mixed in at random signal-to-noise ratios between -6 and 24 dB. Records 118 and 119
and the noise stretches used in the NSTDB test records are left out, so NSTDB remains a test set.

**Set by hand, not fitted:** the heart-rate override (20-300 bpm), the noise override and the density-valley settings,
the paper model's per-recording stage unchanged.

**Chosen with the development databases in view.** Which five RR features, their parameters (ectopic folding 0.85/1.15,
minimum length 24) and the timing measure's settings were chosen during v2 development on AFDB, LTAFDB, SHDB-AF, SPH,
SPHDB, IRIDIA-AF, Lithuania, NSRDB, NSTDB and CinC 2017. VitalDB and MIMIC-III AF played no part in any choice.

**What changed from v2.1.** v2.1 had five more numbers: an offset and four link constants that turned the rhythm unit's
score into evidence, chosen on the development databases. v2.2 removes them (offset 0, identity link); nothing else
changed. Whether to recalibrate the score on MITDB instead was settled on MITDB before any other database was scored:
record-wise 8-fold cross-validation through the full per-recording stage gave F1 77.47 for the raw log-odds and 74.85
with a balanced Platt fit on out-of-fold scores, so v2.2 uses the raw log-odds.

| F1 (%) | v2.2 | v2.1 (constants tuned on the development databases) |
|---|---|---|
| mean of the 7 development databases | 94.58 | 95.16 |
| VitalDB (unseen) | 97.74 | 97.17 |
| MIMIC-III AF (unseen) | 98.64 | 98.85 |

The five constants bought 0.58 points on the databases they were tuned on and nothing on the two unseen ones
(without them, VitalDB +0.57 and MIMIC-III AF -0.21).

## How well it works

![v2.2 against v1 and four released networks](../docs/figures/v2_comparison.png)

Window F1 (%) unless stated. Networks as released (decision threshold 0.5); their results with a threshold tuned on
MITDB are in [`comparison.csv`](comparison.csv), with every value below.

| | v2.2 | v1 (paper) | ArNetECG | ArNet2 | ECGFounder | Net1D |
|---|---|---|---|---|---|---|
| AFDB | 95.54 | 97.01 | 91.85 | 97.03 | 95.23 | 86.36 |
| LTAFDB | 98.05 | 97.19 | 96.00 | 97.44 | 95.09 | 94.38 |
| SHDB-AF | 88.52 | 86.84 | 93.09 | 92.96 | 81.85 | 87.79 |
| SPH | 99.72 | 99.81 | 99.33 | 94.80 | 94.22 | 93.21 |
| SPHDB | 90.40 | 91.42 | 96.18 | 93.77 | 97.96 | 85.07 |
| IRIDIA-AF | 96.76 | 95.48 | 87.42 | 96.02 | 89.52 | 92.20 |
| Lithuania | 93.09 | 90.39 | 88.32 | 52.87 | 63.41 | 82.68 |
| **mean of 7** | **94.58** | 94.02 | 93.17 | 89.27 | 88.18 | 88.81 |
| NSRDB, specificity | 100.00 | 99.25 | 100.00 | 99.84 | 99.73 | 99.94 |
| NSTDB (noise), specificity | 100.00 | 91.11 | 100.00 | 88.65 | 79.44 | 98.52 |
| CinC 2017, out of scope | 83.21 | 77.30 | 83.97 | 77.70 | 48.11 | 73.41 |
| **VitalDB (unseen)** | **97.74** | 94.80 | 96.20 | 93.02 | 90.39 | 90.87 |
| v2.2 minus model [95% CI] | | +2.94 [+0.80, +5.54] | +1.54 [-0.70, +4.37] | +4.72 [+1.40, +9.58] | +7.35 [+4.65, +10.63] | +6.87 [+4.34, +9.79] |
| **MIMIC-III AF (unseen)** | **98.64** | 98.00 | 86.84 | 97.24 | 96.47 | 91.12 |
| v2.2 minus model [95% CI] | | +0.65 [-0.54, +3.03] | +11.80 [-0.05, +27.82] | +1.40 [+0.14, +3.56] | +2.18 [+0.04, +5.42] | +7.53 [+3.38, +12.16] |
| parameters | 89 | about 600 | 2.43 M | 1.62 M | 30.8 M | 30.7 M |
| training data | MITDB, 24 h | MITDB, 24 h | UVAF, 51,386 h | UVAF, 51,386 h | HEEDB, about 30,000 h | CinC 2017, about 70 h |

v2.2's CinC 2017 value is window F1 from `v2.reproduce` (787 recordings with a full window; v2.1 82.14 the same way).

Intervals resample patients (2,000 resamples). VitalDB and MIMIC-III AF played no part in any choice. SHDB-AF was
assembled by the developers of ArNetECG and ArNet2 (their external test set).

**Unseen databases.** Both are rebuilt from their public sources (`afpipe/unseen.py`) and scored by
`v2/compare_unseen.py`, the same rules for every model: the whole recording runs, labelled windows inside the annotated
interval are scored, F1 is pooled over windows (v1: mean of its 10 seeds).
- VitalDB: labels of the VitalDB Arrhythmia Database v1.0.0 (PhysioNet, doi 10.13026/axd6-wm13); reference beats are
  those labelled AFIB/AFL or a non-AF rhythm (Noise, Unclassifiable and unlabelled beats are not). Lead II (500 Hz) of
  the whole case from VitalDB's per-track CSV service; 481 cases, 9,835 scored windows. v2.1 first scored 98.13 here
  (4 Dec 2026); the service's signals now end 10-25 samples earlier, which moves a few windows (459 of 481 cases as
  scored; cases 387 and 746 hold most of the difference), so the rebuild gives v2.1 97.17. The networks move by 0.06
  or less.
- MIMIC-III AF: lead II (125 Hz) of the MIMIC-III Waveform Database Matched Subset with Bashar et al.'s AF onset/offset
  sheet (45 subjects, 23 with AF; for AF subjects the waveform holding the onset, scored from onset to offset). Rebuilds
  as scored on 4 Dec 2026 (v2.1 and v1 exactly, networks within 0.1).

**The claim this supports:** with every number fitted on 24 h of MITDB and no operating point tuned on other data, v2.2
scores F1 97.74 on VitalDB and 98.64 on MIMIC-III AF, two databases no model had seen, matching or exceeding four
released deep networks trained on up to 51,386 h. Its lead over ArNetECG lies within the interval on both (VitalDB
+1.54 [-0.70, +4.37], MIMIC-III AF +11.80 [-0.05, +27.82]); against the other three networks every interval lies above
zero. On the seven development databases its mean is 94.58, 1.41 above ArNetECG (93.17).

## Known limits

- **Long organised AF or flutter with intermediate RR variability** (SHDB-AF, a few patients): hours-long episodes called
  non-AF. Within those recordings the scores still separate AF from sinus; the per-recording cut lands too high.
- **Slow AF** (SPHDB, ventricular rate 40-60 bpm, low RR variability): missed. MITDB holds almost none.
- **AF-like irregular rhythms labelled non-AF** (Lithuania recordings 015, 008, 004 hold most of its false alarms).
  Some stretches look like AF on the ECG; this may be the reference.
- **Short strips are out of scope.** A decision needs 64 beats (about a minute), and the per-recording stage needs many
  windows. Use v2.2 on recordings of tens of minutes or more; CinC 2017 is reported only as an out-of-scope check.
- Single lead; input in millivolts.

## History

- v2.2 (17 Dec 2026, model sha256 3558dfc2...): v2.1 without its externally chosen offset and link (above).
- v2.1 (4 Dec 2026, model sha256 f5de2e91..., kept as `model_v2.1.json`): timing evidence fitted on MITDB in place of
  v2.0's hand-set mapping; seven-database mean 95.10 -> 95.16, VitalDB 98.16 -> 98.13, MIMIC-III 98.88 -> 98.85 (as
  first scored).
- v2.0 (1 Dec 2026, model sha256 a7448993...): timing evidence mapped by hand-set constants chosen on the external
  databases.
- Tried and not adopted: P-wave terms on a 1-30 Hz stream, alternative per-recording cuts, a per-recording HMM,
  per-database adaptation, and (Dec 2026) boosted-stump curves on the same five features in place of the logistic unit,
  which won MITDB cross-validation but lost on every external database.

## Intended use

Research and benchmarking of AF detection in long single-lead recordings (Holter, patch, bedside monitors).
**Not a medical device and not validated for clinical decisions.**
