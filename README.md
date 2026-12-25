# heart-brain-pipeline

What happens between the heart and the brain during an epileptic seizure? This pipeline looks at recordings made directly on the brain (electrocorticography, ECoG) together with the heart signal (electrocardiogram, ECG), using a public dataset of 35 patients.

![Heart rate around the start of a seizure](figures/heart-rate-timing.png)

*Top: change in heart rate around the start of the seizure in the brain (grey = patients, black = average). Bottom: when the rise begins in each seizure.*

## Main results

1. **The heart usually follows the brain.** Heart rate starts to rise a median of 12 seconds after the seizure starts in the brain (95 % confidence interval 8 to 18). This used 53 seizures from 21 patients; 19 showed a clear rise, and in two of them it usually came before the start.
2. **Heart rate rose in all 16 patients with a readable ECG** (at least half of the seizure), by 26 beats per minute on average (95 % confidence interval 17 to 35).
3. **No clear brain response to single heartbeats.** 75 of 775 electrode pairs follow the heartbeat, but 65 of them start too early to be a response. They are most likely the pulse moving an electrode, or ECG leaking in. A study without this check could report them as a finding.

![Most signals that follow the heartbeat start too early](figures/hep-all-patients.png)

*Left: electrode pairs that follow the heartbeat, per patient. Right: the four pairs that passed every check. They are small and vary between recordings.*

All results, step by step: [docs/results.md](docs/results.md).

## Limits

- Movement ruins the ECG, so the usable seizures may be the calmer ones.
- The heartbeat-response test is weak. During seizures, a typical pair had to change by about 52 µV to be noticed.
- The dataset has no electrode positions, so we cannot say which brain areas are involved.
- The timing depends on when clinicians marked the start of the seizure.
- This is a student project and has not been peer reviewed. It is not for medical use.

## Run it

Needs Python 3.10 or newer.

```
pip install -r requirements.txt
python -m pytest                      # checks the methods on made-up signals
python scripts/heart-rate-timing.py   # result 1, no download
python scripts/heart-rate-change.py   # result 2, no download
python scripts/run-hep-all.py         # result 3, reads about 4 GB and saves 2.3 GB
```

Figures go to `outputs/`. The first two scripts use the tables stored in `tables/`.

## What is where

| Path | What it does |
|---|---|
| `src/hbp/ecg.py` | finds heartbeats and scores how trustworthy each one is |
| `src/hbp/hep.py` | averages the brain signal around heartbeats, compares it with fake heartbeats, flags signals that start too early |
| `src/hbp/timing.py` | finds the moment the heart rate starts to rise |
| `src/hbp/load.py`, `openneuro.py` | read the recordings and the seizure labels |
| `scripts/run-pt1.py`, `run-hep.py` | the first tests, on one patient |
| `scripts/find-clean-ecg.py` | checks every seizure in the dataset for a readable ECG |
| `tables/clean-ecg.csv` | the result: which seizures have a readable ECG |

## Data and credits

- **Data:** Li A. and colleagues, *Epilepsy-iEEG-Multicenter-Dataset*, OpenNeuro [ds003029](https://openneuro.org/datasets/ds003029) (CC0). The authors ask to cite: Li A. et al., *Neural fragility as an EEG marker of the seizure onset zone*, Nature Neuroscience 2021, [doi:10.1038/s41593-021-00901-w](https://doi.org/10.1038/s41593-021-00901-w) (preprint [doi:10.1101/862797](https://doi.org/10.1101/862797)).
- **Pulse and ECG artifacts in ECoG were described before us:** Kern M. et al., *Heart cycle-related effects on event-related potentials, spectral power changes, and connectivity patterns in the human ECoG*, NeuroImage 2013, [doi:10.1016/j.neuroimage.2013.05.042](https://doi.org/10.1016/j.neuroimage.2013.05.042).
- **Earlier work on heart rate before seizures:** Bruno E. et al., *Pre-ictal heart rate changes: a systematic review and meta-analysis*, Seizure 2018, [doi:10.1016/j.seizure.2018.01.003](https://doi.org/10.1016/j.seizure.2018.01.003).
- **Software:** MNE-Python (Gramfort A. et al. 2013, [doi:10.3389/fnins.2013.00267](https://doi.org/10.3389/fnins.2013.00267)) and NeuroKit2 (Makowski D. et al. 2021, [doi:10.3758/s13428-020-01516-y](https://doi.org/10.3758/s13428-020-01516-y)).

Code: MIT licence.
