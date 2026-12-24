"""step 3a: which seizures in the dataset have an ecg clean enough for step 2?

run from the repo root:
    python scripts/find-clean-ecg.py
this reads 11 gb from openneuro (nothing is kept on disk), so the result is saved in
tables/clean-ecg.csv and stored in the repo. there is no need to run it again.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hbp.ecg import GOOD_BEAT, beat_quality, detect_r_peaks, fix_polarity, hrv_in_window  # noqa: E402
from hbp.load import good_brain_channels, seizure_times  # noqa: E402
from hbp.openneuro import ecg_names, list_seizures, read_header, stream_channels  # noqa: E402

BASELINE_S = 60.0     # length of the pre-seizure window, ending at onset
MIN_COVERAGE = 0.5    # at least half of each window needs a readable ecg
MIN_BEATS = 50        # and at least this many good beats before and during


def check(name: str, parts: dict[str, str]) -> dict:
    """score the ecg of one seizure. problems are written down in "note", not hidden."""
    row = {"seizure": name, "patient": name.split()[0], "note": ""}
    try:
        names, sfreq = read_header(parts["ieeg.vhdr"])
        leads = ecg_names(names)
        if not leads:
            raise ValueError("no ecg channel")
        onset, offset = seizure_times(parts["events.tsv"])
        start = max(0.0, onset - BASELINE_S)
        row |= {"seizure_s": offset - onset, "brain_channels": len(good_brain_channels(parts["channels.tsv"]))}

        signal = stream_channels(parts["ieeg.eeg"], names, leads)
        ecg = signal[0] - signal[1] if len(leads) == 2 else signal[0]
        ecg, _ = fix_polarity(ecg - np.median(ecg), sfreq, t_ref=(start, onset))
        r_peaks = detect_r_peaks(ecg, sfreq)
        score = beat_quality(ecg, r_peaks, sfreq, t_ref=(start, onset))
        t = r_peaks / sfreq
        for window, (a, b) in {"before": (start, onset), "during": (onset, offset)}.items():
            res = hrv_in_window(r_peaks, score, sfreq, a, b)
            row |= {
                f"beats_{window}": int(((score >= GOOD_BEAT) & (t >= a) & (t < b)).sum()),
                f"coverage_{window}": res["coverage"],
                f"HR_{window}": res["HR_bpm"],
            }
    except Exception as problem:  # one bad file must not stop the other 105
        row["note"] = str(problem) or type(problem).__name__
    return row


def main() -> None:
    seizures = list_seizures()
    print(f"checking {len(seizures)} seizures")
    with ThreadPoolExecutor(4) as pool:
        table = pd.DataFrame(pool.map(lambda item: check(*item), seizures.items()))
    table["usable"] = (
        (table["coverage_before"] >= MIN_COVERAGE)
        & (table["coverage_during"] >= MIN_COVERAGE)
        & (table["beats_before"] >= MIN_BEATS)
        & (table["beats_during"] >= MIN_BEATS)
    )
    table = table[[c for c in table.columns if c != "note"] + ["note"]]
    out = Path(__file__).resolve().parents[1] / "tables"
    out.mkdir(exist_ok=True)
    table.round(3).to_csv(out / "clean-ecg.csv", index=False)
    if table["note"].ne("").any():
        print(table.loc[table["note"].ne(""), "note"].value_counts().to_string(), "\n")
    good = table[table["usable"]]
    print(good.round(2).to_string(index=False))
    print(f"\n{len(good)} of {len(table)} seizures are usable, from {good['patient'].nunique()} patients")


if __name__ == "__main__":
    main()
