"""ecg (electrocardiogram) helpers: r-peak detection and hrv (heart-rate variability)."""
from __future__ import annotations

import mne
import neurokit2 as nk
import numpy as np
import pandas as pd


def get_ecg(raw: mne.io.BaseRaw, ch_pos: str = "EKG1", ch_neg: str = "EKG2") -> np.ndarray:
    """bipolar ecg (ekg1 - ekg2) in microvolts.

    subtracting the two leads removes noise they share, like a bipolar eeg montage.
    """
    data = raw.get_data(picks=[ch_pos, ch_neg]) * 1e6  # volts -> microvolts
    return data[0] - data[1]


def fix_polarity(ecg: np.ndarray, sfreq: float) -> tuple[np.ndarray, bool]:
    """flip the ecg if its main deflection points down (leads wired the other way).

    returns (signal, was_inverted). the r-peak detector expects upward spikes.
    """
    fixed, inverted = nk.ecg_invert(ecg, sampling_rate=sfreq)
    return np.asarray(fixed), bool(inverted)


def detect_r_peaks(ecg: np.ndarray, sfreq: float) -> np.ndarray:
    """clean the ecg and return r-peak sample indices (one per heartbeat).

    call fix_polarity first so the r-peaks point up.
    """
    cleaned = nk.ecg_clean(ecg, sampling_rate=sfreq)
    _, info = nk.ecg_peaks(cleaned, sampling_rate=sfreq, correct_artifacts=True)
    return np.asarray(info["ECG_R_Peaks"], dtype=int)


RR_MIN_MS = 300.0   # 200 bpm: anything shorter is almost surely a false peak
RR_MAX_MS = 2000.0  # 30 bpm: anything longer is almost surely a missed peak


def hrv_in_window(r_peaks: np.ndarray, sfreq: float, t_start: float, t_end: float) -> dict:
    """heart rate and time-domain hrv for r-peaks between t_start and t_end (seconds).

    meannn = average time between beats (ms); hr = 60000 / meannn (beats/min);
    rmssd = root mean square of successive beat-to-beat differences (ms),
    a standard short-term hrv measure.
    beat intervals outside rr_min_ms..rr_max_ms are dropped as detection errors;
    n_dropped reports how many, so bad windows are visible instead of hidden.
    """
    t = r_peaks / sfreq
    sel = r_peaks[(t >= t_start) & (t < t_end)]
    nan = {"n_beats": len(sel), "n_dropped": 0, "HR_bpm": np.nan, "MeanNN_ms": np.nan, "RMSSD_ms": np.nan}
    if len(sel) < 4:
        return nan
    rr_all = np.diff(sel) / sfreq * 1000.0
    keep = (rr_all >= RR_MIN_MS) & (rr_all <= RR_MAX_MS)
    rr_ms = rr_all[keep]
    if len(rr_ms) < 3:
        return {**nan, "n_dropped": int((~keep).sum())}
    # rmssd only uses pairs of neighbouring intervals that were both kept
    succ = np.diff(rr_all)[keep[:-1] & keep[1:]]
    return {
        "n_beats": int(len(sel)),
        "n_dropped": int((~keep).sum()),
        "HR_bpm": 60000.0 / rr_ms.mean(),
        "MeanNN_ms": rr_ms.mean(),
        "RMSSD_ms": float(np.sqrt(np.mean(succ ** 2))) if len(succ) else np.nan,
    }


def heart_rate_series(r_peaks: np.ndarray, sfreq: float) -> pd.DataFrame:
    """instantaneous heart rate (bpm) at each beat, for plotting over time."""
    t = r_peaks / sfreq
    rr_s = np.diff(t)
    return pd.DataFrame({"time_s": t[1:], "hr_bpm": 60.0 / rr_s})
