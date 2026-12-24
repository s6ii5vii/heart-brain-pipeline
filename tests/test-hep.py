"""checks on made-up brain signals where the right answer is known."""
import numpy as np
import pytest

from hbp.hep import (
    HEP_S,
    RATE_HZ,
    SPIKE_S,
    bipolar_pairs,
    compare_to_fake,
    heartbeat_locked,
    locked_power,
    locked_too_early,
    match_beats,
    similarity,
    subtract_neighbours,
)

NAMES = [f"A{i}" for i in range(1, 7)]


@pytest.fixture(scope="module")
def made_up():
    """six electrodes for 150 s: random brain waves, ecg leaking into all, a true response in A3 only."""
    rng = np.random.default_rng(3)
    n = int(150 * RATE_HZ)
    beats = np.cumsum(rng.normal(0.85, 0.04, 160)) + 1.0
    beats = beats[beats < 148]
    t = np.arange(n) / RATE_HZ
    smooth = np.hanning(15) / np.hanning(15).sum()
    brain = np.stack([np.convolve(rng.normal(0, 60, n), smooth, mode="same") for _ in NAMES])
    leak = sum(40.0 * np.exp(-0.5 * ((t - b) / 0.012) ** 2) for b in beats)
    response = sum(20.0 * np.exp(-0.5 * ((t - b - 0.3) / 0.04) ** 2) for b in beats)
    signals = brain + leak
    signals[2] += response
    return signals, beats


def test_pairs_stay_on_one_strip_and_skip_gaps():
    names = ["G7", "G8", "G9", "G10", "AD1", "AD2", "AD4"]
    assert bipolar_pairs(names) == [("G7", "G8"), ("G9", "G10"), ("AD1", "AD2")]


def test_leaked_ecg_is_seen_before_and_gone_after_subtracting(made_up):
    signals, beats = made_up
    pairs = bipolar_pairs(NAMES)
    raw = heartbeat_locked(signals, beats, n_fake=200)
    sub = heartbeat_locked(subtract_neighbours(signals, NAMES, pairs), beats, n_fake=200)
    assert similarity(raw["mean"], SPIKE_S) > 0.8
    assert (compare_to_fake(raw["mean"], raw["fake"], SPIKE_S)["p"] < 0.05).all()
    assert (compare_to_fake(sub["mean"], sub["fake"], SPIKE_S)["p"] >= 0.05).all()


def test_true_response_is_found_only_where_it_was_put(made_up):
    signals, beats = made_up
    pairs = bipolar_pairs(NAMES)
    res = heartbeat_locked(subtract_neighbours(signals, NAMES, pairs), beats, n_fake=200)
    p = compare_to_fake(res["mean"], res["fake"], HEP_S)["p"]
    assert [pair for pair, value in zip(pairs, p) if value < 0.05] == [("A2", "A3"), ("A3", "A4")]


def test_pulse_on_one_electrode_is_flagged(made_up):
    """a smooth wave that repeats with every beat looks like a response, but starts too early."""
    signals, beats = made_up
    t = np.arange(signals.shape[1]) / RATE_HZ
    phase = np.interp(t, beats, np.arange(len(beats)))
    pulsing = signals.copy()
    pulsing[4] += 40.0 * np.sin(2 * np.pi * phase)
    pairs = bipolar_pairs(NAMES)
    res = heartbeat_locked(subtract_neighbours(pulsing, NAMES, pairs), beats, n_fake=200)
    above = compare_to_fake(res["mean"], res["fake"], HEP_S)["p"] < 0.05
    early = locked_too_early(res["mean"], res["fake"])
    with_a5 = np.array(["A5" in pair for pair in pairs])
    assert above[with_a5].all()  # it does pass the first check ...
    assert early[with_a5].all()  # ... and the pulse check catches it


def test_matched_beats_have_the_same_spacing():
    rng = np.random.default_rng(0)
    before = rng.normal(850, 60, (80, 2))
    during = rng.normal(700, 90, (200, 2))
    b, d = match_beats(before, during)
    assert len(b) == len(d) > 20
    assert len(set(b)) == len(b) and len(set(d)) == len(d)
    assert np.abs(before[b] - during[d]).max() <= 75
    assert match_beats(before, before - 500)[0].size == 0


def test_locked_power_is_zero_for_noise_and_right_for_a_response(made_up):
    signals, beats = made_up
    pairs = bipolar_pairs(NAMES)
    res = heartbeat_locked(subtract_neighbours(signals, NAMES, pairs), beats, n_fake=200)
    power = locked_power(res["mean"], res["fake"], HEP_S)
    t = np.arange(HEP_S[0], HEP_S[1] + 1e-9, 1 / RATE_HZ)
    true_power = np.mean((20 * np.exp(-0.5 * ((t - 0.3) / 0.04) ** 2)) ** 2)
    with_a3 = np.array(["A3" in pair for pair in pairs])
    assert power[with_a3] == pytest.approx(true_power, rel=0.35)
    assert np.abs(power[~with_a3]).max() < 0.1 * true_power
