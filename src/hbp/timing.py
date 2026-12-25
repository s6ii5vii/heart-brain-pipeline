"""when does the heart speed up, compared with the start of the seizure in the brain?

all times are in seconds from the start of the seizure: negative = before it.
"""
from __future__ import annotations

import numpy as np

from hbp.ecg import good_intervals

SECONDS = np.arange(-100, 61)   # the stretch of recording we look at
SMOOTH_S = 2.5                  # each second uses the beats up to 2.5 s before and after it
USUAL_S = (-60, -20)            # the patient's usual heart rate is measured here
SEARCH_S = (-20, 60)            # a rise is looked for here
MIN_RISE_BPM = 10.0             # a rise must be at least this large ...
MIN_RISE_SD = 3.0               # ... and this many times the patient's normal ups and downs
HOLD_S = 5                      # and last this many seconds


def heart_rate_trace(r_peaks: np.ndarray, score: np.ndarray, sfreq: float, onset: float) -> np.ndarray:
    """heart rate for every second in seconds. empty (nan) where no beat can be trusted."""
    rr_ms, ok = good_intervals(r_peaks, score, sfreq)
    middle = (r_peaks[:-1] + r_peaks[1:]) / 2.0 / sfreq - onset
    out = np.full(len(SECONDS), np.nan)
    for i, second in enumerate(SECONDS):
        near = ok & (np.abs(middle - second) <= SMOOTH_S)
        if near.any():
            out[i] = 60000.0 / np.median(rr_ms[near])
    return out


def usual(trace: np.ndarray, shift: int = 0) -> tuple[float, float]:
    """the patient's usual heart rate and its normal spread, from usual_s.

    the spread is taken from the median distance to the middle, so one odd beat cannot
    blow it up. returns nan if fewer than 20 seconds are readable.
    """
    part = trace[(SECONDS >= USUAL_S[0] + shift) & (SECONDS < USUAL_S[1] + shift)]
    part = part[~np.isnan(part)]
    if len(part) < 20:
        return np.nan, np.nan
    middle = np.median(part)
    return float(middle), float(1.4826 * np.median(np.abs(part - middle)))


def find_rise(trace: np.ndarray, shift: int = 0, stop: int = SEARCH_S[1]) -> float:
    """first second when the heart rate goes up and stays up; nan if it never does.

    shift moves everything earlier (e.g. -40), to a time when nothing should happen.
    that tells us how often the rule finds a rise by accident.
    """
    middle, spread = usual(trace, shift)
    limit = middle + max(MIN_RISE_BPM, MIN_RISE_SD * spread)
    for second in range(SEARCH_S[0] + shift, stop + shift - HOLD_S + 1):
        part = trace[(SECONDS >= second) & (SECONDS < second + HOLD_S)]
        if not np.isnan(part[0]) and np.isnan(part).sum() <= 1 and np.nanmin(part) >= limit:
            return float(second - shift)
    return np.nan


def readable(trace: np.ndarray, start: int, stop: int) -> float:
    """share of seconds from start to stop that have a heart rate."""
    return float((~np.isnan(trace[(SECONDS >= start) & (SECONDS < stop)])).mean())
