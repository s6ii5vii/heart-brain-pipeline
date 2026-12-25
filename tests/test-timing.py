"""checks on made-up heartbeats that speed up at a known moment."""
import numpy as np
import pytest

from hbp.load import brain_onset
from hbp.timing import find_rise, heart_rate_trace, usual

SFREQ = 1000.0
ONSET = 120.0


def beats(rise_at: float, before: float = 70.0, after: float = 100.0, seed: int = 0) -> np.ndarray:
    """heartbeats from 0 to 200 s; the rate changes rise_at seconds from the seizure start."""
    rng, t, out = np.random.default_rng(seed), 0.0, []
    while t < 200:
        out.append(t)
        rate = after if t >= ONSET + rise_at else before
        t += 60.0 / rate * (1 + rng.normal(0, 0.02))
    return np.round(np.array(out) * SFREQ).astype(int)


@pytest.mark.parametrize("rise_at", [-12, 0, 15, 40])
def test_rise_is_found_at_the_right_time(rise_at):
    r = beats(rise_at)
    trace = heart_rate_trace(r, np.ones(len(r)), SFREQ, ONSET)
    assert find_rise(trace) == pytest.approx(rise_at, abs=2)
    assert usual(trace)[0] == pytest.approx(70, abs=2)


def test_steady_heart_has_no_rise():
    for seed in range(20):
        r = beats(500, seed=seed)
        trace = heart_rate_trace(r, np.ones(len(r)), SFREQ, ONSET)
        assert np.isnan(find_rise(trace)) and np.isnan(find_rise(trace, shift=-40, stop=0))


def test_unreadable_beats_leave_gaps_and_no_rise_is_invented():
    r = beats(0)
    score = np.where((r / SFREQ > ONSET - 5) & (r / SFREQ < ONSET + 100), 0.0, 1.0)
    trace = heart_rate_trace(r, score, SFREQ, ONSET)
    assert np.isnan(trace[-50:]).all() and np.isnan(find_rise(trace))


@pytest.mark.parametrize(
    "events, expected",
    [
        ([(59.8, "SZ EVENT # (PB SZ)"), (60.8, "Z ELECTROGRAPHIC ONS")], 60.8),
        ([(97.8, "??clinical onset"), (99, "EEG onset")], 99),
        ([(60, "eeg sz start"), (91, "eeg sz end")], 60),
        ([(59, "SZ EVENT # (PB SZ)"), (64.7, "z awakens")], None),
        ([(97.4, "sz"), (109.6, "clinical onset")], None),
        ([(105.9, "?onset ?TT1 then PST")], None),
    ],
)
def test_only_clear_brain_starts_are_used(tmp_path, events, expected):
    file = tmp_path / "events.tsv"
    file.write_text("onset\ttrial_type\n" + "".join(f"{t}\t{label}\n" for t, label in events))
    if expected is None:
        with pytest.raises(ValueError):
            brain_onset(file)
    else:
        assert brain_onset(file) == expected
