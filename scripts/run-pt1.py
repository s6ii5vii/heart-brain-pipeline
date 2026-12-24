"""step 1: heart rate and hrv before vs. during the pt1 seizure.

run from the repo root:
    python scripts/run_pt1.py
outputs go to ./outputs/ (git-ignored).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hbp.ecg import detect_r_peaks, fix_polarity, get_ecg, heart_rate_series, hrv_in_window  # noqa: E402
from hbp.load import find_pt1_files, load_raw, seizure_times  # noqa: E402

BASELINE_S = 60.0  # length of the pre-seizure window, ending at onset


def main() -> None:
    out = Path("outputs")
    out.mkdir(exist_ok=True)

    vhdr, events = find_pt1_files()
    raw = load_raw(vhdr)
    sfreq = raw.info["sfreq"]
    onset, offset = seizure_times(events)
    print(f"Recording: {raw.times[-1]:.1f} s at {sfreq:.0f} Hz | seizure {onset:.2f}-{offset:.2f} s")

    ecg, inverted = fix_polarity(get_ecg(raw), sfreq)
    print(f"ECG polarity flipped: {inverted}")
    r_peaks = detect_r_peaks(ecg, sfreq)
    print(f"Detected {len(r_peaks)} R-peaks")

    windows = {
        "pre-seizure": (max(0.0, onset - BASELINE_S), onset),
        "seizure": (onset, offset),
        "post-seizure": (offset, raw.times[-1]),
    }
    table = pd.DataFrame(
        {name: hrv_in_window(r_peaks, sfreq, a, b) for name, (a, b) in windows.items()}
    ).T
    table.index.name = "window"
    print("\n", table.round(1))
    table.to_csv(out / "hrv_by_window.csv")

    # figure 1: instantaneous heart rate over the whole recording
    hr = heart_rate_series(r_peaks, sfreq)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(hr["time_s"], hr["hr_bpm"], lw=0.8, color="black")
    ax.axvspan(onset, offset, alpha=0.15, color="gray", label="seizure")
    ax.set(xlabel="Time (s)", ylabel="Heart rate (bpm)", title="pt1: heart rate across the recording")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "heart_rate.png", dpi=150)

    # figure 2: 10 s of ecg with detected r-peaks in three windows, to check detection by eye
    check_windows = {
        "rest (20-30 s)": (20.0, 30.0),
        "seizure onset": (onset - 5, onset + 5),
        "mid-seizure": (onset + 40, onset + 50),
    }
    fig, axes = plt.subplots(len(check_windows), 1, figsize=(10, 7.5))
    for ax, (label, (t0, t1)) in zip(axes, check_windows.items()):
        i0, i1 = int(t0 * sfreq), int(t1 * sfreq)
        pk = r_peaks[(r_peaks >= i0) & (r_peaks < i1)]
        ax.plot(raw.times[i0:i1], ecg[i0:i1], lw=0.6, color="black")
        ax.plot(pk / sfreq, ecg[pk], "o", ms=4, mfc="none", color="black")
        if t0 <= onset <= t1:
            ax.axvline(onset, ls="--", color="gray")
        ax.set(ylabel="ECG (µV)", title=label)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(out / "ecg_peaks_check.png", dpi=150)

    print(f"\nSaved: {out/'hrv_by_window.csv'}, {out/'heart_rate.png'}, {out/'ecg_peaks_check.png'}")


if __name__ == "__main__":
    main()
