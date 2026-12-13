# tenhz-af v2.1: model card

A single-lead atrial fibrillation (AF) detector that reads the ECG through a 10 Hz min-max representation.
It is a later, smaller version of the model in the paper (v1, `afpipe/`, reproduced by `reproduce.py`).
v1 stays in the repository unchanged so the paper can be reproduced; **v2.1 is the one to use.**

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
```

## What it does

| step | v1 (paper) | v2.1 |
|---|---|---|
| beats | TiTen on the 10 Hz min-max stream of the 8-25 Hz band-passed ECG | same |
| rhythm evidence per 64-beat window | about 87 sparse logistic regressions on 20 hand-made features | one logistic unit on 5 RR-interval features |
| extra evidence | none | how steady the timing of the most negative pre-QRS stream point is, and how large the pre-QRS activity is |
| noise | windows below 3 dB of the 10 Hz noise estimate give no evidence | all AF evidence scaled by the same noise estimate (0 at 3.75 dB, full at 12 dB) |
| per recording | density-valley recalibration, 2-state HMM, heart-rate and noise overrides | same |
| stored numbers in use | about 600 | 94 |

## What it learned, and from where

The detector holds two kinds of knowledge.

**What AF looks like — learned from MITDB only (48 recordings, 24 h).** Every weight is fitted there:

| part | fitted on |
|---|---|
| rhythm unit (5 weights, bias, feature scaling) | MITDB, 13,279 windows |
| 10 Hz noise estimate (`guard_titen.csv`, 34 numbers) | MITDB with added noise: 46 recordings x 8 noisy copies |
| noise ramp (2 numbers) | MITDB with added noise |
| timing evidence (logistic on two timing measures, 7 numbers) | MITDB with added noise, 12,537 windows (`python -m v2.fit_timing`) |

"Added noise" means excerpts of the three noise-only recordings of the MIT-BIH Noise Stress Test Database (baseline
wander, electrode motion, muscle), mixed in at random signal-to-noise ratios between -6 and 24 dB. Records 118 and 119
and the noise stretches used in the NSTDB test records are left out, so NSTDB remains a test set.

**Where to draw the line in a real population — set from experience.** Five constants (an offset and four link
constants that turn the rhythm unit's score into evidence) set the operating point. They were chosen during development
on the external databases, much as a clinician's threshold comes from seeing many populations. Two checks:

- *Fitted on MITDB alone they fail.* A logistic calibration on MITDB learns MITDB's own AF share (an intercept of -2.04)
  and loses 1-5 F1 points on AFDB, LTAFDB and IRIDIA-AF. MITDB's mix of AF and ectopy is not typical.
- *They are general, not memorised.* Chosen again with each Holter database left out (grid search, best mean F1 on the
  other six), they score the left-out database almost as well: mean 94.80 against 95.16 with the frozen constants
  (Lithuania -1.73, IRIDIA-AF -0.42, others within 0.33). So about 0.4 points of the development mean is optimism.
  Two chosen values lay at the edge of the search grid.
- On VitalDB and MIMIC-III, which played no part in choosing them, the same constants held (F1 97.17 and 98.85).

The feature set and the model design were also developed while working with the external databases. The per-recording
stage (valley, HMM, overrides) is the paper model's, unchanged.

In short: the concept is learned from 24 h of MITDB; the experience is five numbers.

## How well it works

![v2.1 against v1 and four released networks](../docs/figures/v2_comparison.png)

Window F1 (%) unless stated. Networks as released (decision threshold 0.5); their results with a threshold tuned on
MITDB are in [`comparison.csv`](comparison.csv), with every value below.

| | v2.1 | v1 (paper) | ArNetECG | ArNet2 | ECGFounder | Net1D |
|---|---|---|---|---|---|---|
| AFDB | 97.70 | 97.01 | 91.85 | 97.03 | 95.23 | 86.36 |
| LTAFDB | 98.16 | 97.19 | 96.00 | 97.44 | 95.09 | 94.38 |
| SHDB-AF | 88.78 | 86.84 | 93.09 | 92.96 | 81.85 | 87.79 |
| SPH | 99.79 | 99.81 | 99.33 | 94.80 | 94.22 | 93.21 |
| SPHDB | 92.42 | 91.42 | 96.18 | 93.77 | 97.96 | 85.07 |
| IRIDIA-AF | 97.01 | 95.48 | 87.42 | 96.02 | 89.52 | 92.20 |
| Lithuania | 92.30 | 90.39 | 88.32 | 52.87 | 63.41 | 82.68 |
| **mean of 7** | **95.16** (94.80 left-one-out) | 94.02 | 93.17 | 89.27 | 88.18 | 88.81 |
| NSRDB, specificity | 100.00 | 99.25 | 100.00 | 99.84 | 99.73 | 99.94 |
| NSTDB (noise), specificity | 100.00 | 91.11 | 100.00 | 88.65 | 79.44 | 98.52 |
| CinC 2017, recording F1 (out of scope) | 81.95 | 77.30 | 83.97 | 77.70 | 48.11 | 73.41 |
| **VitalDB (unseen)** | **97.17** | 94.80 | 96.20 | 93.02 | 90.39 | 90.87 |
| v2.1 minus model [95% CI] | | +2.37 [+0.05, +4.94] | +0.97 [-1.70, +4.06] | +4.15 [+0.52, +8.81] | +6.78 [+3.94, +9.91] | +6.30 [+3.59, +9.10] |
| **MIMIC-III AF (unseen)** | **98.85** | 98.00 | 86.84 | 97.24 | 96.47 | 91.12 |
| v2.1 minus model [95% CI] | | +0.85 [-0.17, +3.21] | +12.01 [+0.26, +27.95] | +1.61 [+0.30, +3.81] | +2.38 [+0.27, +5.55] | +7.73 [+3.49, +12.38] |
| parameters | 94 | about 600 | 2.43 M | 1.62 M | 30.8 M | 30.7 M |
| training data | MITDB, 24 h | MITDB, 24 h | UVAF, 51,386 h | UVAF, 51,386 h | HEEDB, about 30,000 h | CinC 2017, about 70 h |

Intervals resample patients (2,000 resamples). VitalDB and MIMIC-III were scored once with v2.1 (4 Dec 2026), and
played no part in any choice. SHDB-AF was assembled by the developers of ArNetECG and ArNet2 (their external test set).

**Unseen databases.** Both are rebuilt from their public sources (`afpipe/unseen.py`) and scored by
`v2/compare_unseen.py`, the same rules for every model: the whole recording runs, labelled windows inside the annotated
interval are scored, F1 is pooled over windows (v1: mean of its 10 seeds).
- VitalDB: labels of the VitalDB Arrhythmia Database v1.0.0 (PhysioNet, doi 10.13026/axd6-wm13); reference beats are
  those labelled AFIB/AFL or a non-AF rhythm (Noise, Unclassifiable and unlabelled beats are not). Lead II (500 Hz) of
  the whole case from VitalDB's per-track CSV service; 481 cases, 9,835 scored windows. First scored at 98.13 for v2.1
  (4 Dec 2026); the service's signals now end 10-25 samples earlier, which moves a few windows (459 of 481 cases as
  scored; cases 387 and 746 hold most of the difference), so the rebuild gives 97.17. The networks move by 0.06 or less.
- MIMIC-III AF: lead II (125 Hz) of the MIMIC-III Waveform Database Matched Subset with Bashar et al.'s AF onset/offset
  sheet (45 subjects, 23 with AF; for AF subjects the waveform holding the onset, scored from onset to offset). Rebuilds
  as scored on 4 Dec 2026 (v2.1 and v1 exactly, networks within 0.1).

**The claim this supports:** on two databases no model had seen, v2.1 matches or exceeds four released deep networks
trained on up to 51,386 h. Its 94 stored numbers are weights and scalings fitted on 24 h of MITDB (with added noise for
the noise-related parts), five operating-point constants set from experience, and fixed design constants of the
measurements and the per-recording stage. Against ArNetECG on VitalDB the difference is within the interval.

## Known limits

- **Long organised AF or flutter with intermediate RR variability** (SHDB-AF, a few patients): hours-long episodes called
  non-AF. Within those recordings the scores still separate AF from sinus; the per-recording cut lands too high.
- **Slow AF** (SPHDB, ventricular rate 40-60 bpm, low RR variability): missed. MITDB holds almost none.
- **AF-like irregular rhythms labelled non-AF** (Lithuania recordings 015, 008, 004 hold 70% of its false alarms).
  Some stretches look like AF on the ECG; this may be the reference.
- **Short strips are out of scope.** A decision needs 64 beats (about a minute), and the per-recording stage needs many
  windows. Use v2.1 on recordings of tens of minutes or more; CinC 2017 is reported only as an out-of-scope check.
- Single lead; input in millivolts.

## History

- v2.0 (1 Dec 2026, model sha256 a7448993...): timing evidence mapped by hand-set constants (centre, scale, a ±1 cap, a
  per-recording gate and an amplitude cut-off), chosen on the external databases. v2.1 replaces them with the MITDB
  fit; seven-database mean 95.10 -> 95.16, Lithuania +0.83 [+0.33, +1.52], NSRDB specificity 99.81 -> 100, no database
  significantly worse; VitalDB 98.16 -> 98.13, MIMIC-III 98.88 -> 98.85.
- Tried and not adopted: P-wave terms on a 1-30 Hz stream, alternative per-recording cuts, a per-recording HMM,
  per-database adaptation, and the operating point fitted on MITDB alone.

## Intended use

Research and benchmarking of AF detection in long single-lead recordings (Holter, patch, bedside monitors).
**Not a medical device and not validated for clinical decisions.**
