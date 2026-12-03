# tenhz-af v2: model card

A single-lead atrial fibrillation (AF) detector that reads the ECG through a 10 Hz min-max representation.
It is a later, smaller version of the model in the paper (v1, `afpipe/`, reproduced by `reproduce.py`).
v1 stays in the repository unchanged so the paper can be reproduced; **v2 is the one to use.**

```python
from v2 import detect
out = detect(ecg_mv, fs)        # one lead, millivolts, fs in Hz
out["af"], out["t_start"], out["t_end"], out["af_burden"]
```
```
python -m v2 path/to/record --out windows.csv        # WFDB record; or .npy/.csv with --fs
python -m v2.reproduce                                # results table below, from the raw databases (download.py)
python tests/test_v2.py
```

## What it does

| step | v1 (paper) | v2 |
|---|---|---|
| beats | TiTen on the 10 Hz min-max stream of the 8-25 Hz band-passed ECG | same |
| rhythm evidence per 64-beat window | about 87 sparse logistic regressions on 20 hand-made features | one logistic unit on 5 RR-interval features |
| extra evidence | none | timing of the most negative pre-QRS stream point (how steady it is across beats) |
| noise | windows below 3 dB of the 10 Hz noise estimate give no evidence | all AF evidence scaled by the same noise estimate (0 at 3.75 dB, full at 12 dB) |
| per recording | density-valley recalibration, 2-state HMM, heart-rate and noise overrides | same |
| stored numbers | about 600 | 95 (42 rhythm unit and stage, 17 timing, 2 noise ramp, 34 noise estimate) |
| trained on | MITDB (24 h, 48 recordings) | MITDB |

`v2/model.json` (sha256 `a744899379230e32...`, checked by the tests) holds every number; it also carries an unused
`pcheck` block from development, kept so the file's hash stays that of the frozen model.

## How well it works

![v2 against v1 and four released networks](../docs/figures/v2_comparison.png)

Window F1 (%) unless stated. Networks as released (decision threshold 0.5). All values and the networks' results at the
MITDB-optimal threshold are in [`comparison.csv`](comparison.csv).

| | v2 | v1 (paper) | ArNetECG | ArNet2 | ECGFounder | Net1D |
|---|---|---|---|---|---|---|
| AFDB | 97.54 | 97.01 | 91.85 | 97.03 | 95.23 | 86.36 |
| LTAFDB | 98.13 | 97.19 | 96.00 | 97.44 | 95.09 | 94.38 |
| SHDB-AF | 88.92 | 86.84 | 93.09 | 92.96 | 81.85 | 87.79 |
| SPH | 99.79 | 99.81 | 99.33 | 94.80 | 94.22 | 93.21 |
| SPHDB | 92.72 | 91.42 | 96.18 | 93.77 | 97.96 | 85.07 |
| IRIDIA-AF | 97.16 | 95.48 | 87.42 | 96.02 | 89.52 | 92.20 |
| Lithuania | 91.47 | 90.39 | 88.32 | 52.87 | 63.41 | 82.68 |
| **mean of 7 (development)** | **95.10** | 94.02 | 93.17 | 89.27 | 88.18 | 88.81 |
| NSRDB, specificity | 99.81 | 99.25 | 100.00 | 99.84 | 99.73 | 99.94 |
| NSTDB (noise), specificity | 100.00 | 91.11 | 100.00 | 88.65 | 79.44 | 98.52 |
| CinC 2017, recording F1 | 81.89 | 77.30 | 83.97 | 77.70 | 48.11 | 73.41 |
| **VitalDB (unseen)** | **98.16** | 95.33 | 96.14 | 92.96 | 90.34 | 90.84 |
| v2 minus model [95% CI] | | +2.84 [+0.86, +5.04] | +2.02 [-0.23, +5.22] | +5.20 [+1.74, +9.87] | +7.82 [+5.67, +10.58] | +7.32 [+5.33, +9.64] |
| **MIMIC-III AF (unseen)** | **98.88** | 98.00 | 86.92 | 97.24 | 96.47 | 91.11 |
| v2 minus model [95% CI] | | +0.89 [-0.13, +3.14] | +11.97 [+0.69, +27.73] | +1.64 [+0.32, +3.83] | +2.42 [+0.35, +5.38] | +7.77 [+3.54, +12.35] |
| parameters | 95 | about 600 | 2.43 M | 1.62 M | 30.8 M | 30.7 M |

Intervals resample patients (2,000 resamples). Read the two blocks differently:

- **Development databases.** v2's hand-set timing constants and its noise ramp were chosen while looking at these
  results, so v2's lead here is optimistic. The networks were not tuned on them, except that SHDB-AF was built by the
  developers of ArNetECG and ArNet2 (their external test set).
- **Unseen databases (VitalDB, MIMIC-III AF).** Every model was scored once, with nothing tuned on them. This is the
  fair comparison. v2 has the highest F1 on both; the difference from ArNetECG on VitalDB and from v1 on MIMIC-III is
  within the interval. The claim it supports: **v2 is at least as accurate as the released networks, with over
  10,000 times fewer parameters** (and about 0.004 s of laptop CPU per hour of ECG).

## Known limits

- **Long organised AF or flutter with intermediate RR variability** (SHDB-AF, a few patients): hours-long episodes are
  called non-AF. Within those recordings the scores still separate AF from sinus (median within-recording AUC 0.999);
  the per-recording cut lands too high.
- **Slow AF** (SPHDB, ventricular rate 40-60 bpm, low RR variability): missed.
- **AF-like irregular rhythms labelled non-AF** (Lithuania recordings 015, 008, 004 hold 70% of its false alarms;
  without them Lithuania F1 is 96.93). Some stretches look like AF on the ECG; this may be the reference.
- Single lead, at least 64 beats per decision (about one minute); input in millivolts.
- Tried and rejected during development (no gain on all databases): P-wave terms on a 1-30 Hz stream, alternative
  per-recording cuts, a per-recording HMM, per-database adaptation.

## Intended use

Research and benchmarking of AF detection in long single-lead recordings (Holter, patch, bedside monitors).
**Not a medical device and not validated for clinical decisions.**
