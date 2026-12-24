"""ecg (electrocardiogram) helpers: r-peak detection, beat quality and hrv (heart-rate variability)."""
from __future__ import annotations

import mne
import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt


GOOD_BEAT = 0.9      # beats scoring below this are not used
SIZE_MIN = 0.4       # allowed beat height, as a multiple of the normal beat
SIZE_MAX = 2.5
RR_MIN_MS = 300.0    # 200 bpm: anything shorter is almost surely a false peak
RR_MAX_MS = 2000.0   # 30 bpm: anything longer is almost surely a missed peak
NEAR_S = 5.0         # an interval is compared with the others within 5 s of it
MAX_JUMP = 0.3       # and may differ from their median by at most 30 %
MIN_COVERAGE = 0.5   # a window needs usable beat intervals for half its length


def get_ecg(raw: mne.io.BaseRaw, ch_pos: str = "EKG1", ch_neg: str = "EKG2") -> np.ndarray:
    """bipolar ecg (ekg1 - ekg2) in microvolts.

    subtracting the two leads removes noise they share, like a bipolar eeg montage.
    """
    data = raw.get_data(picks=[ch_pos, ch_neg]) * 1e6  # volts -> microvolts
    return data[0] - data[1]


def fix_polarity(ecg: np.ndarray, sfreq: float, t_ref: tuple[float, float] | None = None) -> tuple[np.ndarray, bool]:
    """flip the ecg if its main deflection points down (leads wired the other way).

    returns (signal, was_inverted). the r-peak detector expects upward spikes.
    in every 2 s block, which holds at least one beat, we take the point furthest from zero.
    if most of those points are negative, the ecg is upside down.
    t_ref (start, end in seconds) limits the check to a calm stretch, away from seizure noise.
    neurokit has the same check, but it needs about 5 gb of memory for a 5-minute recording.
    """
    a, b = (0, len(ecg)) if t_ref is None else (int(t_ref[0] * sfreq), int(t_ref[1] * sfreq))
    calm = nk.ecg_clean(ecg[a:b], sampling_rate=int(round(sfreq)))
    size = int(2.0 * sfreq)
    blocks = calm[: len(calm) // size * size].reshape(-1, size)
    furthest = blocks[np.arange(len(blocks)), np.abs(blocks).argmax(axis=1)]
    inverted = bool(np.median(furthest) < 0)
    return (-ecg if inverted else ecg), inverted


def qrs_band(ecg: np.ndarray, sfreq: float) -> np.ndarray:
    """keep 5-25 hz, where the qrs (the sharp spike of a heartbeat) is strongest.

    this removes slow drift and most muscle noise. the filter runs forwards and
    backwards, so it does not shift the r-peaks in time.
    """
    sos = butter(3, [5.0, 25.0], btype="bandpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, ecg)


def detect_r_peaks(ecg: np.ndarray, sfreq: float) -> np.ndarray:
    """return r-peak sample indices (one per detected beat).

    call fix_polarity first so the r-peaks point up.
    neurokit's artifact correction is off on purpose: it moves peaks and adds
    peaks where no beat was seen. we mark bad beats with beat_quality instead.
    """
    qrs = qrs_band(ecg, sfreq)
    _, info = nk.ecg_peaks(qrs, sampling_rate=sfreq, correct_artifacts=False)
    peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
    # move each peak to the highest point within 40 ms
    half = int(0.040 * sfreq)
    peaks = peaks[(peaks >= half) & (peaks < len(qrs) - half)]
    return np.unique([k - half + int(np.argmax(qrs[k - half : k + half + 1])) for k in peaks]).astype(int)


def beat_quality(ecg: np.ndarray, r_peaks: np.ndarray, sfreq: float, t_ref: tuple[float, float]) -> np.ndarray:
    """how much each beat looks like this person's normal beat (correlation, max 1).

    the normal beat is the median of all beats in t_ref (start, end in seconds),
    a calm stretch before the seizure. noise and unusually shaped beats score low.
    a beat much smaller or larger than normal scores 0, whatever its shape.
    """
    qrs = qrs_band(ecg, sfreq)
    half = int(0.050 * sfreq)
    score = np.full(len(r_peaks), np.nan)
    inside = (r_peaks >= half) & (r_peaks < len(qrs) - half)
    beats = np.array([qrs[k - half : k + half + 1] for k in r_peaks[inside]])
    t = r_peaks[inside] / sfreq
    ref = (t >= t_ref[0]) & (t < t_ref[1])
    if ref.sum() < 10:
        raise ValueError("need at least 10 beats in t_ref to build the normal beat")
    template = np.median(beats[ref], axis=0)
    size = np.ptp(beats, axis=1) / np.ptp(template)
    shape = np.array([np.corrcoef(b, template)[0, 1] for b in beats])
    score[inside] = np.where((size >= SIZE_MIN) & (size <= SIZE_MAX), shape, 0.0)
    return score


def good_intervals(r_peaks: np.ndarray, score: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    """beat-to-beat intervals (ms) and which ones to trust.

    an interval is trusted only if the beats at both ends are good, its length is
    possible for a heart, and it agrees with at least two others close by. the last
    rule removes lone matches in noise and gaps where a beat was missed.
    interval i runs from beat i to beat i + 1.
    """
    good = score >= GOOD_BEAT  # nan compares as false
    rr_ms = np.diff(r_peaks) / sfreq * 1000.0
    ok = good[:-1] & good[1:] & (rr_ms >= RR_MIN_MS) & (rr_ms <= RR_MAX_MS)
    t = r_peaks[:-1] / sfreq
    agrees = np.zeros_like(ok)
    for i in np.flatnonzero(ok):
        near = rr_ms[ok & (np.abs(t - t[i]) <= NEAR_S)]
        middle = np.median(near)
        agrees[i] = len(near) >= 3 and abs(rr_ms[i] - middle) <= MAX_JUMP * middle
    return rr_ms, agrees


def hrv_in_window(r_peaks: np.ndarray, score: np.ndarray, sfreq: float, t_start: float, t_end: float) -> dict:
    """heart rate and hrv (heart-rate variability) between t_start and t_end (seconds).

    meannn = average time between normal beats (ms); hr = 60000 / meannn (beats/min);
    rmssd = root mean square of successive beat-to-beat differences (ms),
    a standard short-term hrv measure.
    coverage = share of the window filled by trusted intervals. below min_coverage
    the numbers are left empty, because the few beats left may not represent the window.
    """
    t = r_peaks / sfreq
    rr_ms, ok = good_intervals(r_peaks, score, sfreq)
    inside = (t[:-1] >= t_start) & (t[1:] < t_end)
    use = ok & inside
    out = {
        "n_beats": int(((t >= t_start) & (t < t_end)).sum()),
        "n_good_intervals": int(use.sum()),
        "coverage": float(rr_ms[use].sum() / 1000.0 / (t_end - t_start)),
        "HR_bpm": np.nan,
        "MeanNN_ms": np.nan,
        "RMSSD_ms": np.nan,
    }
    if out["coverage"] < MIN_COVERAGE:
        return out
    # rmssd only uses pairs of neighbouring intervals that are both trusted
    pairs = use[:-1] & use[1:]
    out["MeanNN_ms"] = float(rr_ms[use].mean())
    out["HR_bpm"] = 60000.0 / out["MeanNN_ms"]
    if pairs.any():
        out["RMSSD_ms"] = float(np.sqrt(np.mean(np.diff(rr_ms)[pairs] ** 2)))
    return out


def heart_rate_series(r_peaks: np.ndarray, score: np.ndarray, sfreq: float) -> pd.DataFrame:
    """heart rate (bpm) at each beat; empty where the interval is not trusted."""
    rr_ms, ok = good_intervals(r_peaks, score, sfreq)
    return pd.DataFrame({"time_s": r_peaks[1:] / sfreq, "hr_bpm": np.where(ok, 60000.0 / rr_ms, np.nan)})
