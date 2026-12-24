"""step 1: heart rate and hrv before vs. during the pt1 seizure.

run from the repo root:
    python scripts/run-pt1.py
outputs go to ./outputs/ (git-ignored).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hbp.ecg import (  # noqa: E402
    GOOD_BEAT,
    beat_quality,
    detect_r_peaks,
    fix_polarity,
    get_ecg,
    heart_rate_series,
    hrv_in_window,
)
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
    start = max(0.0, onset - BASELINE_S)
    score = beat_quality(ecg, r_peaks, sfreq, t_ref=(start, onset))
    good = score >= GOOD_BEAT
    print(f"Detected {len(r_peaks)} R-peaks, {good.sum()} look like a normal beat")

    windows = {
        "pre-seizure": (start, onset),
        "seizure": (onset, offset),
        "post-seizure": (offset, raw.times[-1]),
    }
    table = pd.DataFrame(
        {name: hrv_in_window(r_peaks, score, sfreq, a, b) for name, (a, b) in windows.items()}
    ).T
    table.index.name = "window"
    print("\n", table.round(2).to_string())
    table.to_csv(out / "hrv-by-window.csv")

    # figure 1: heart rate over the whole recording, trusted intervals only
    hr = heart_rate_series(r_peaks, score, sfreq)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(hr["time_s"], hr["hr_bpm"], "o-", ms=2.5, lw=0.8, color="black")
    ax.axvspan(onset, offset, alpha=0.15, color="gray", label="seizure")
    ax.set(xlabel="Time (s)", ylabel="Heart rate (bpm)", title="pt1: heart rate from trusted beats (gaps = ECG not usable)")
    ax.set_xlim(0, raw.times[-1])
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "heart-rate.png", dpi=150)

    # figure 2: 10 s of ecg in four windows, to check by eye which beats are kept
    check_windows = {
        "rest (20-30 s)": (20.0, 30.0),
        "seizure onset": (onset - 5, onset + 5),
        "mid-seizure": (onset + 40, onset + 50),
        "after seizure": (offset + 35, offset + 45),
    }
    fig, axes = plt.subplots(len(check_windows), 1, figsize=(10, 10))
    for ax, (label, (t0, t1)) in zip(axes, check_windows.items()):
        i0, i1 = int(t0 * sfreq), int(t1 * sfreq)
        inside = (r_peaks >= i0) & (r_peaks < i1)
        ax.plot(raw.times[i0:i1], ecg[i0:i1], lw=0.6, color="black")
        for keep, marker, name in ((good, "o", "kept"), (~good, "x", "not used")):
            pk = r_peaks[inside & keep]
            ax.plot(pk / sfreq, ecg[pk], marker, ms=5, mfc="none", color="black", ls="none", label=name)
        if t0 <= onset <= t1:
            ax.axvline(onset, ls="--", color="gray")
        ax.set(ylabel="ECG (µV)", title=label)
    axes[0].legend(loc="upper right", ncols=2, bbox_to_anchor=(1.0, 1.2), frameon=False)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(out / "ecg-peaks-check.png", dpi=150)

    print(f"\nSaved: {out/'hrv-by-window.csv'}, {out/'heart-rate.png'}, {out/'ecg-peaks-check.png'}")


if __name__ == "__main__":
    main()
