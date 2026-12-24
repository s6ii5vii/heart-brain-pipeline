# heart-brain-pipeline
How the heart and brain change during a seizure: heart-rate variability and heartbeat-evoked potentials from simultaneous electrocorticography (ECoG) and electrocardiogram (ECG) recordings, built on MNE and NeuroKit2.

## Run it

```
pip install -r requirements.txt
python scripts/run-pt1.py
python -m pytest
```

The first run downloads MNE's epilepsy ECoG recording (about 105 MB). Results go to `outputs/`.

## Status

- [x] Step 1: heart rate and heart-rate variability before, during and after a seizure. Each beat is compared with the patient's own normal beat, and a window is left empty when less than half of it has a readable ECG.
- [ ] Step 2: heartbeat-evoked potentials, the brain's response to each heartbeat.
