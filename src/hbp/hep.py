"""hep (heartbeat-evoked potential) helpers: the average brain signal around each heartbeat."""
from __future__ import annotations

import re

import mne
import numpy as np

BAND_HZ = (1.0, 40.0)     # brain signal kept: removes slow drift and 60 hz mains noise
RATE_HZ = 250.0           # signals are thinned to this rate after filtering
EPOCH_S = (-0.2, 0.6)     # piece cut around each heartbeat (0 = r-peak)
SPIKE_S = (-0.05, 0.05)   # where leaked ecg is strongest
HEP_S = (0.2, 0.5)        # where a brain response is looked for
EARLY_S = (-0.2, 0.05)    # too early for the brain to have answered this heartbeat
REJECT = 4.0              # drop a piece this many times larger than the pair's typical piece


def bipolar_pairs(names: list[str], row_length: int = 8) -> list[tuple[str, str]]:
    """neighbouring electrodes on the same strip or grid row, e.g. ("ATT1", "ATT2").

    pairs never cross from one strip to another, never jump over a missing or bad
    electrode, and never wrap from the end of one grid row to the start of the next
    (grids in this dataset are numbered in rows of 8, so 8 and 9 are not neighbours).
    """
    have, pairs = set(names), []
    for name in names:
        found = re.fullmatch(r"([A-Za-z]+)(\d+)", name)
        if not found:
            continue
        strip, number = found[1], int(found[2])
        if number % row_length == 0:
            continue
        other = f"{strip}{number + 1}"
        if other in have:
            pairs.append((name, other))
    return pairs


def prepare(signal: np.ndarray, sfreq: float) -> np.ndarray:
    """filter to band_hz and thin to rate_hz. works on one signal or many (rows).

    some headers round the sampling rate (499.75 instead of 500 hz), so a rate within
    0.5 % of a multiple of rate_hz is accepted.
    """
    out = mne.filter.filter_data(np.atleast_2d(signal).astype(float), sfreq, *BAND_HZ, verbose="ERROR")
    step = sfreq / RATE_HZ
    if abs(step - round(step)) > 0.005 * step or round(step) < 1:
        raise ValueError(f"{sfreq} Hz cannot be thinned evenly to {RATE_HZ} Hz")
    return out[:, :: round(step)]


def subtract_neighbours(signals: np.ndarray, names: list[str], pairs: list[tuple[str, str]]) -> np.ndarray:
    """one row per pair: first electrode minus second. anything both share cancels out."""
    row = {name: i for i, name in enumerate(names)}
    return np.stack([signals[row[a]] - signals[row[b]] for a, b in pairs])


def epoch_times() -> np.ndarray:
    """time of each sample in a piece, in seconds from the r-peak."""
    return np.arange(round(EPOCH_S[0] * RATE_HZ), round(EPOCH_S[1] * RATE_HZ) + 1) / RATE_HZ


def cut(signals: np.ndarray, beats_s: np.ndarray) -> np.ndarray:
    """cut a piece around every beat. returns signals x beats x times."""
    offsets = np.round(epoch_times() * RATE_HZ).astype(int)
    index = np.round(np.asarray(beats_s) * RATE_HZ).astype(int)[:, None] + offsets[None, :]
    if index.min() < 0 or index.max() >= signals.shape[1]:
        raise ValueError("a beat is too close to the edge of the recording")
    return signals[:, index]


def average(pieces: np.ndarray, limit: np.ndarray) -> np.ndarray:
    """mean over beats, for each signal, without pieces whose height is above limit."""
    keep = np.ptp(pieces, axis=2) <= limit[:, None]
    return np.einsum("sbt,sb->st", pieces, keep) / np.maximum(keep.sum(axis=1), 1)[:, None]


def size_limit(pieces: np.ndarray) -> np.ndarray:
    """largest piece allowed for each signal: reject times its median height."""
    return REJECT * np.median(np.ptp(pieces, axis=2), axis=1)


def fake_beats(beats_s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """move every beat by its own random amount, up to half a beat interval either way.

    the fake beats sit in the same stretch of recording, so they see the same brain
    waves, but they are no longer lined up with the heart.
    """
    half = np.median(np.diff(np.sort(beats_s))) / 2.0
    return beats_s + rng.uniform(-half, half, len(beats_s))


def heartbeat_locked(signals: np.ndarray, beats_s: np.ndarray, n_fake: int = 1000, seed: int = 0) -> dict:
    """average around the real beats, and the same average around n_fake sets of fake beats."""
    pieces = cut(signals, beats_s)
    limit = size_limit(pieces)
    rng = np.random.default_rng(seed)
    fake = np.stack([average(cut(signals, fake_beats(beats_s, rng)), limit) for _ in range(n_fake)])
    return {"mean": average(pieces, limit), "fake": fake.astype(np.float32), "n_beats": len(beats_s)}


def compare_to_fake(mean: np.ndarray, fake: np.ndarray, window_s: tuple[float, float]) -> dict:
    """is the real average larger than chance anywhere in window_s?

    z = size of the average in units of its chance spread (from the fake beats).
    limit = the largest z that chance alone reaches anywhere, over all signals and times,
    in 95 % of the fake sets. using the largest one accounts for testing many signals at once.
    """
    t = epoch_times()
    w = (t >= window_s[0] - 1e-9) & (t <= window_s[1] + 1e-9)
    centre, spread = fake.mean(axis=0), fake.std(axis=0)
    z = (mean - centre) / spread
    peak_fake = np.abs((fake - centre) / spread)[:, :, w].max(axis=(1, 2))
    peak = np.abs(z[:, w]).max(axis=1)
    p = (1 + (peak_fake[None, :] >= peak[:, None]).sum(axis=1)) / (1 + len(peak_fake))
    return {"z": z, "peak_z": peak, "p": p, "limit": float(np.quantile(peak_fake, 0.95))}


def locked_too_early(mean: np.ndarray, fake: np.ndarray) -> np.ndarray:
    """true for signals that already follow the heart in early_s, before a response is possible.

    leaked ecg does this, and so does the pulse: an electrode near a beating blood vessel
    moves with every beat and gives a smooth wave that fills the whole heart cycle.
    subtracting neighbours does not remove the pulse, because it sits on one electrode.
    each signal is compared only with its own fake averages, at p < 0.05. that is easy to
    trigger on purpose: it is better to lose a true response than to believe a false one.
    """
    t = epoch_times()
    w = (t >= EARLY_S[0] - 1e-9) & (t <= EARLY_S[1] + 1e-9)
    centre, spread = fake.mean(axis=0), fake.std(axis=0)
    peak = np.abs((mean - centre) / spread)[:, w].max(axis=1)
    peak_fake = np.abs((fake - centre) / spread)[:, :, w].max(axis=2)
    p = (1 + (peak_fake >= peak).sum(axis=0)) / (1 + len(peak_fake))
    return p < 0.05


def similarity(mean: np.ndarray, window_s: tuple[float, float]) -> float:
    """how alike the averages of all signals are in window_s (median correlation).

    near 1 means every signal shows the same thing. that alone does not prove leaked ecg:
    noise from the shared reference electrode does it too. compare it with the similarity
    of averages around fake beats, which should be clearly lower if the ecg is the cause.
    """
    t = epoch_times()
    w = (t >= window_s[0]) & (t <= window_s[1])
    c = np.corrcoef(mean[:, w])
    return float(np.median(c[np.triu_indices(len(c), 1)]))


def ecg_likeness(mean: np.ndarray, ecg_mean: np.ndarray, window_s: tuple[float, float]) -> np.ndarray:
    """correlation of each signal's average with the ecg's average in window_s."""
    t = epoch_times()
    w = (t >= window_s[0]) & (t <= window_s[1])
    return np.array([np.corrcoef(m[w], ecg_mean[w])[0, 1] for m in mean])


def match_beats(before_rr: np.ndarray, during_rr: np.ndarray, tolerance_ms: float = 75.0) -> tuple[np.ndarray, np.ndarray]:
    """pick beats before and during the seizure that have the same spacing.

    each row holds the interval before and after one beat (ms). a faster heart brings the
    next beat, its ecg and its pulse closer, which changes the average even if the brain
    does nothing. so every beat is paired with the most similar unused beat from the other
    side, and dropped if either interval differs by more than tolerance_ms.
    returns the row numbers of the matched beats, in the same order on both sides.
    """
    if not len(before_rr) or not len(during_rr):
        return np.array([], int), np.array([], int)
    gap = np.abs(before_rr[:, None, :] - during_rr[None, :, :]).max(axis=2)
    order = np.dstack(np.unravel_index(np.argsort(gap, axis=None), gap.shape))[0]
    used_b, used_d, out = set(), set(), []
    for b, d in order:
        if gap[b, d] > tolerance_ms:
            break
        if b not in used_b and d not in used_d:
            used_b.add(b)
            used_d.add(d)
            out.append((b, d))
    out = np.array(sorted(out), int).reshape(-1, 2)
    return out[:, 0], out[:, 1]


def locked_power(mean: np.ndarray, fake: np.ndarray, window_s: tuple[float, float]) -> np.ndarray:
    """how strongly each signal follows the heart in window_s, with chance taken off (uv squared).

    an average of random noise still has some size, and more of it in a noisy recording.
    the fake beats measure that size, so it can be subtracted. 0 = no response.
    """
    t = epoch_times()
    w = (t >= window_s[0] - 1e-9) & (t <= window_s[1] + 1e-9)
    return (mean[:, w] ** 2).mean(axis=1) - (fake[:, :, w] ** 2).mean(axis=(0, 2))
