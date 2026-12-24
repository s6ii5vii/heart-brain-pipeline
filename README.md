# heart-brain-pipeline
How the heart and brain change during a seizure: heart-rate variability and heartbeat-evoked potentials from simultaneous electrocorticography (ECoG) and electrocardiogram (ECG) recordings, built on MNE and NeuroKit2.

## Run it

```
pip install -r requirements.txt
python scripts/run-pt1.py
python scripts/run-hep.py
python -m pytest
```

`run-pt1.py` downloads MNE's epilepsy ECoG recording (about 105 MB). `run-hep.py` downloads the four seizures of the same patient (`sub-pt01`) from [OpenNeuro ds003029](https://openneuro.org/datasets/ds003029) (about 510 MB). Results go to `outputs/`.

## Status

- [x] Step 1: heart rate and heart-rate variability before, during and after a seizure. Each beat is compared with the patient's own normal beat, and a window is left empty when less than half of it has a readable ECG.
- [x] Step 2: heartbeat-evoked potentials (HEP), the brain's response to each heartbeat, tested against averages around fake heartbeats and checked for leaked ECG and for the pulse.

## What step 2 found in pt1

- No confirmed HEP. Before the seizures, 12 of 68 electrode pairs follow the heartbeat more than chance, but 11 of them already do so before the brain could have responded. They look like the pulse moving an electrode. The one pair left, SF5-SF6, is not consistent across the four recordings.
- No difference between before and during seizure 4. This is a weak test: only a change of roughly 160 µV or more would have been visible in a typical pair.
- The check for signals that start too early was added after seeing the first results. It can only remove findings, not add them.

This is one patient, and seizure 4 was chosen because its ECG is readable. The patient stayed aware during it, so it may not represent stronger seizures.
