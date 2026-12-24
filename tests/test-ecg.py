"""checks on a made-up ecg where the true beats are known."""
import neurokit2 as nk
import numpy as np
import pytest

from hbp.ecg import GOOD_BEAT, beat_quality, detect_r_peaks, fix_polarity, hrv_in_window

SFREQ = 1000.0


@pytest.fixture(scope="module")
def ecg():
    """two minutes at about 70 bpm; seconds 60-90 are buried in noise."""
    sig = 1000.0 * nk.ecg_simulate(duration=120, sampling_rate=int(SFREQ), heart_rate=70, noise=0.01, random_state=1)
    rng = np.random.default_rng(0)
    sig[60_000:90_000] += rng.normal(0, 5000, 30_000)
    return sig


def analyse(sig):
    peaks = detect_r_peaks(sig, SFREQ)
    return peaks, beat_quality(sig, peaks, SFREQ, t_ref=(0, 60))


def test_clean_window_gives_the_right_heart_rate(ecg):
    peaks, score = analyse(ecg)
    res = hrv_in_window(peaks, score, SFREQ, 0, 60)
    assert res["coverage"] > 0.9
    assert res["HR_bpm"] == pytest.approx(70, abs=2)


def test_noisy_window_is_left_empty(ecg):
    peaks, score = analyse(ecg)
    res = hrv_in_window(peaks, score, SFREQ, 60, 90)
    assert res["coverage"] < 0.5
    assert np.isnan(res["HR_bpm"]) and np.isnan(res["RMSSD_ms"])


def test_odd_beats_do_not_raise_rmssd(ecg):
    """turn one beat in ten upside down: rmssd should barely change."""
    peaks, score = analyse(ecg)
    before = hrv_in_window(peaks, score, SFREQ, 0, 60)["RMSSD_ms"]
    odd = ecg.copy()
    changed = peaks[(peaks > 5_000) & (peaks < 55_000)][::10]
    for k in changed:
        odd[k - 60 : k + 60] *= -1
    peaks2, score2 = analyse(odd)
    near = [np.argmin(np.abs(peaks2 - k)) for k in changed]
    assert (score2[near] < GOOD_BEAT).all()
    after = hrv_in_window(peaks2, score2, SFREQ, 0, 60)["RMSSD_ms"]
    assert after == pytest.approx(before, rel=0.25)


def test_upside_down_ecg_is_flipped_back(ecg):
    clean = ecg[:60_000]
    same, flipped = fix_polarity(clean, SFREQ)
    assert not flipped and np.array_equal(same, clean)
    back, flipped = fix_polarity(-clean, SFREQ)
    assert flipped and np.array_equal(back, clean)
