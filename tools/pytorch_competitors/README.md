# Released PyTorch networks as competitors: ECGFounder (single lead) and Net1D (Hong et al., CinC 2017)

Both run as released (weights and decision rule unchanged) and are scored with the paper's label rule
(`afpipe.competitors.window_labels`) on their own native windows. A GPU is advisable: about 0.2 s per hour of ECG on an
A100 against 80-150 s on a 10-core laptop CPU.

| Network | Source and weights | Input | Released AF rule |
|---|---|---|---|
| ECGFounder, single lead | github.com/PKUDigitalHealth/ECGFounder (MIT); `1_lead_ECGFounder.pth` from Hugging Face PKUDigitalHealth/ECGFounder, sha256 `f863a38897fb49a27fec7e44008ea3c7bdbd29c77fa4a02ecbb8c56df4f37603` | 10 s at 500 Hz, official `filter_bandpass` (50 Hz notch, 0.67-40 Hz band-pass, median baseline removal), z-score per window | max(p(AF), p(AFL)) >= 0.5 (classes 5 and 32 of 150) |
| Net1D (Hong et al.) | github.com/hsd1503/resnet1d (Apache-2.0), `trained_model/model.pth` (Git LFS), sha256 `65efeca3f6c445e7fdadf97c38ba28829d201b90163afea8a1f4b4b780c4a440`; trained on CinC 2017 | 10 s at 300 Hz (3000 samples), z-score per window | p(A) >= 0.5 of the softmax over N/A/O/~ |

All of the steps below are done by one command, after `python reproduce.py` has written the ArNet outputs:

```
python tools/pytorch_competitors/run_all.py [--torch-python /path/to/python]
```

The individual steps, for reference:

```
pip install torch numpy scipy pandas wfdb
git clone https://github.com/PKUDigitalHealth/ECGFounder tools/pytorch_competitors/ECGFounder    # then download 1_lead_ECGFounder.pth
GIT_LFS_SKIP_SMUDGE=1 git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false clone https://github.com/hsd1503/resnet1d tools/pytorch_competitors/resnet1d_hong   # LFS off: the weights come from the next line
curl -L -o tools/pytorch_competitors/resnet1d_hong/model_released.pth https://media.githubusercontent.com/media/hsd1503/resnet1d/master/trained_model/model.pth
python tools/pytorch_competitors/hong_convert.py                        # pickled Net1D -> state dict (weights_only load, explicit allowlist)
python tools/pytorch_competitors/export_npz.py . configs/paper.yaml <npz dir> afdb ltaf ...    # int16 uV per record, with annotations
python tools/pytorch_competitors/run_ecgfounder.py <npz dir> <db> 1_lead_ECGFounder.pth <out>/ecgfounder/<db>.csv.gz
python tools/pytorch_competitors/run_hong.py <npz dir> <db> tools/pytorch_competitors/resnet1d_hong/model_released_state_dict.pt <out>/hong/<db>.csv.gz
python tools/pytorch_competitors/to_competitors.py results/competitors <out>/ecgfounder <out>/hong
```

Then add `competitors: [ArNetECG, ArNet2, ECGFounder, HongNet1D]` to the config and rerun `reproduce.py --skip-competitors`.
Lithuania: use 4 workers (records average about 160 h; 500 Hz resampling needs about 9 GB per worker).
CinC 2017 is Net1D's training data (home ground); its CinC score is not an external test.
