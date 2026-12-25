# heart-brain-pipeline
How the heart and brain change during a seizure: heart-rate variability and heartbeat-evoked potentials from simultaneous electrocorticography (ECoG) and electrocardiogram (ECG) recordings, built on MNE and NeuroKit2.

## Run it

```
pip install -r requirements.txt
python scripts/run-pt1.py
python scripts/run-hep.py
python scripts/heart-rate-change.py
python scripts/run-hep-all.py
python scripts/heart-rate-timing.py
python -m pytest
```

`run-pt1.py` downloads MNE's epilepsy ECoG recording (about 105 MB). `run-hep.py` downloads the four seizures of the same patient (`sub-pt01`) from [OpenNeuro ds003029](https://openneuro.org/datasets/ds003029) (about 510 MB). Results go to `outputs/`.

## Status

- [x] Step 1: heart rate and heart-rate variability before, during and after a seizure. Each beat is compared with the patient's own normal beat, and a window is left empty when less than half of it has a readable ECG.
- [x] Step 2: heartbeat-evoked potentials (HEP), the brain's response to each heartbeat, tested against averages around fake heartbeats and checked for leaked ECG and for the pulse.
- [x] Step 3: find every seizure in the dataset with a readable ECG (`scripts/find-clean-ecg.py`, result in `tables/clean-ecg.csv`) and compare heart rate before and during, across patients.
- [x] Step 4: heartbeat-evoked potentials in all 32 usable seizures (`scripts/run-hep-all.py`, result in `tables/hep-by-patient.csv`).
- [x] Step 5: does the heart speed up before, at or after the start of the seizure in the brain? (`scripts/heart-rate-timing.py`, result in `tables/heart-rate-timing.csv`)

## What step 5 found across patients

The rules were fixed before the results were seen. 53 seizures from 21 patients could be used.

- The heart usually follows the brain. The heart rate starts to rise a median of 12 seconds after the seizure starts in the brain (95 % confidence interval 8 to 18, 19 patients). In 41 of the 46 seizures with a rise, it came at or after the start.
- Just before the start (10 to 3 seconds) the heart rate is slightly above usual: +2.2 beats per minute on average (Wilcoxon p = 0.010). Most of this comes from two patients, sub-pt11 and sub-pt15, whose heart rate rose early in 5 of their 6 seizures. Without them it is +0.8, too small to be useful.
- In those two patients the seizure may have started somewhere the electrodes did not reach, or they may have woken up or moved. The recordings cannot tell us which.
- 7 seizures in 3 patients show no clear rise. Four of them last less than 10 seconds.
- The same rule run 40 seconds earlier, where nothing should happen, found a rise in 1 of 20 seizures.
- Johns Hopkins recordings (sub-jh) are only used when the start in the brain is labelled. Their "SZ EVENT" label seems to mark a button press. Steps 3 and 4 use that label for two seizures of sub-jh102.

## What step 4 found across patients

The rules were fixed before the results were seen.

- No clear HEP. Of 775 electrode pairs in 16 patients, 75 follow the heartbeat more than chance, but 65 of them do so too early to be a response. They are most likely the pulse or leaked ECG.
- Of the 10 left, 4 pairs in 2 patients (sub-pt14 and sub-ummc007) also show up in another recording of the same patient. They are small and their shape varies between recordings. The dataset has no electrode positions, so we cannot check whether they sit where a HEP is expected, and a weak pulse cannot be ruled out.
- No sign that the response changes during the seizure (11 patients, beats matched for spacing, Wilcoxon p = 0.58, no pair above chance). This does not show that nothing changes: in a typical pair only a change of about 52 µV or more would have been visible, which is larger than most of the possible responses themselves.
- Practical lesson: in recordings made directly on the brain, most signals locked to the heartbeat are not brain responses. Check for signals that start too early before reporting a HEP.

## What step 3 found across patients

- 32 of 106 seizures, from 16 of 35 patients, have an ECG that is readable for at least half of the minute before and half of the seizure, with 50 or more good beats in each.
- Heart rate rises during the seizure in all 16 patients, by 26 beats per minute on average (95 % confidence interval 17 to 35, range 3 to 52).
- 36 seizures could not be checked: 23 have no clear end label, 2 no clear start, 8 no ECG channel and 3 files are empty.
- Seizures with a lot of movement tend to lose their ECG, so the usable ones may be the calmer ones.

## What step 2 found in pt1

- No confirmed HEP. Before the seizures, 12 of 68 electrode pairs follow the heartbeat more than chance, but 11 of them already do so before the brain could have responded. They look like the pulse moving an electrode. The one pair left, SF5-SF6, is not consistent across the four recordings.
- No difference between before and during seizure 4. This is a weak test: only a change of roughly 160 µV or more would have been visible in a typical pair.
- The check for signals that start too early was added after seeing the first results. It can only remove findings, not add them.

This is one patient, and seizure 4 was chosen because its ECG is readable. The patient stayed aware during it, so it may not represent stronger seizures.
