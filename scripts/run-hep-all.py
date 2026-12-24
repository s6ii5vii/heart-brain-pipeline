"""step 4: heartbeat-evoked potentials (hep) in every seizure with a readable ecg.

two questions, with the rules fixed before looking at any result:
1. is there a hep in the minute before a seizure?
   a pair counts if it beats chance in 200-500 ms and does not follow the heart too early.
   in patients with several recordings, it must also show up again in another recording.
2. does the hep change during the seizure?
   only beats with the same spacing before and during are compared (at least 30 on each side).
   the deciding test has one number per patient: heart-locked power during minus before.

run from the repo root:
    python scripts/run-hep-all.py
this reads about 4 gb from openneuro. finished seizures are kept in outputs/hep-all/, so it
can be stopped and started again. the results are stored in tables/.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from hbp.ecg import GOOD_BEAT, beat_quality, detect_r_peaks, fix_polarity, good_intervals  # noqa: E402
from hbp.hep import (  # noqa: E402
    EPOCH_S,
    HEP_S,
    RATE_HZ,
    bipolar_pairs,
    compare_to_fake,
    epoch_times,
    heartbeat_locked,
    locked_power,
    locked_too_early,
    match_beats,
    prepare,
    subtract_neighbours,
)
from hbp.load import good_brain_channels, seizure_times  # noqa: E402
from hbp.openneuro import ecg_names, list_seizures, read_header, stream_channels  # noqa: E402

BASELINE_S = 60.0
N_FAKE = 1000
MIN_MATCHED = 30
KEEP = Path("outputs") / "hep-all"


def analyse(seizure: str, parts: dict[str, str]) -> str:
    """averages around real and fake beats for one seizure, saved to disk."""
    file = KEEP / f"{seizure.replace(' ', '-')}.npz"
    if file.exists():
        return f"{seizure}: already done"
    names, sfreq = read_header(parts["ieeg.vhdr"])
    leads = ecg_names(names)
    brain = [n for n in good_brain_channels(parts["channels.tsv"]) if n in names]
    pairs = bipolar_pairs(brain)
    onset, offset = seizure_times(parts["events.tsv"])
    start = max(0.0, onset - BASELINE_S)

    signals = stream_channels(parts["ieeg.eeg"], names, leads + brain)
    ecg = signals[0] - signals[1] if len(leads) == 2 else signals[0]
    ecg, _ = fix_polarity(ecg - np.median(ecg), sfreq, t_ref=(start, onset))
    # headers give nanovolts with a scale of 1 -> microvolts
    slow = subtract_neighbours(prepare(signals[len(leads) :] / 1000.0, sfreq), brain, pairs)
    del signals

    r_peaks = detect_r_peaks(ecg, sfreq)
    score = beat_quality(ecg, r_peaks, sfreq, t_ref=(start, onset))
    t = r_peaks / sfreq
    clock = sfreq / (round(sfreq / RATE_HZ) * RATE_HZ)  # corrects headers that round the rate
    room = (t + EPOCH_S[0] - 1.0 > 0) & (t + EPOCH_S[1] + 1.0 < slow.shape[1] / RATE_HZ / clock)
    before, during = (t >= start) & (t < onset) & room, (t >= onset) & (t < offset) & room
    good = score >= GOOD_BEAT

    rr, ok = good_intervals(r_peaks, score, sfreq)
    middle = np.zeros(len(t), bool)
    middle[1:-1] = ok[:-1] & ok[1:]  # trusted interval on both sides
    around = np.zeros((len(t), 2))
    around[1:-1] = np.column_stack([rr[:-1], rr[1:]])
    b, d = np.flatnonzero(middle & before), np.flatnonzero(middle & during)
    pick_b, pick_d = match_beats(around[b], around[d])

    sets = {"before": t[good & before], "matched_before": t[b[pick_b]], "matched_during": t[d[pick_d]]}
    out = {"pairs": np.array([f"{x}-{y}" for x, y in pairs]), "n_during": int((good & during).sum())}
    for key, beats in sets.items():
        out[f"n_{key}"] = len(beats)
        if len(beats) >= MIN_MATCHED:
            res = heartbeat_locked(slow, np.sort(beats) * clock, N_FAKE)
            out[f"{key}_mean"], out[f"{key}_fake"] = res["mean"].astype(np.float32), res["fake"]
    KEEP.mkdir(parents=True, exist_ok=True)
    np.savez(file, **out)
    return f"{seizure}: {len(sets['before'])} beats before, {len(pick_b)} matched"


def combine(files: list, key: str) -> tuple[list[str], np.ndarray, np.ndarray, int] | None:
    """one average per patient: recordings weighted by their number of beats, shared pairs only."""
    files = [f for f in files if f"{key}_mean" in f]
    if not files:
        return None
    pairs = [p for p in files[0]["pairs"] if all(p in f["pairs"] for f in files)]
    n = np.array([int(f[f"n_{key}"]) for f in files], float)
    mean = fake = 0.0
    for share, f in zip(n / n.sum(), files):
        rows = [list(f["pairs"]).index(p) for p in pairs]
        mean = mean + share * f[f"{key}_mean"][rows]
        fake = fake + share * f[f"{key}_fake"][:, rows]
    return pairs, mean, fake, int(n.sum())


def candidates(mean: np.ndarray, fake: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """pairs above chance in the hep window, and which of those are not too early."""
    above = compare_to_fake(mean, fake, HEP_S)["p"] < 0.05
    return above, above & ~locked_too_early(mean, fake)


def seen_again(files: list) -> tuple[list[str], int]:
    """for every candidate in one recording: is it there in the patient's other recordings?

    tested in the others combined, only at that pair and at the moment it was largest, and
    it must point the same way. chance alone would give 2.5 %.
    returns (names of the pairs seen again, number tested).
    """
    files = [f for f in files if "before_mean" in f]
    t = epoch_times()
    w = np.flatnonzero((t >= HEP_S[0] - 1e-9) & (t <= HEP_S[1] + 1e-9))
    again, tested = [], 0
    for i, first in enumerate(files):
        others = combine(files[:i] + files[i + 1 :], "before")
        if others is None:
            continue
        pairs, mean, fake, _ = others
        for row in np.flatnonzero(candidates(first["before_mean"], first["before_fake"])[1]):
            pair = first["pairs"][row]
            if pair not in pairs:
                continue
            z = (first["before_mean"][row] - first["before_fake"][:, row].mean(0)) / first["before_fake"][:, row].std(0)
            moment = w[np.abs(z[w]).argmax()]
            k = pairs.index(pair)
            z_other = (mean[k, moment] - fake[:, k, moment].mean()) / fake[:, k, moment].std()
            tested += 1
            if z_other * np.sign(z[moment]) > 1.96:
                again.append(str(pair))
    return again, tested


def main() -> None:
    usable = pd.read_csv(REPO / "tables" / "clean-ecg.csv").query("usable")
    web = list_seizures()
    with ProcessPoolExecutor(2) as pool:
        jobs = [pool.submit(analyse, s, web[s]) for s in usable["seizure"]]
        for job in jobs:
            print(job.result(), flush=True)

    rows = []
    for patient, group in usable.groupby("patient"):
        files = [dict(np.load(KEEP / f"{s.replace(' ', '-')}.npz")) for s in group["seizure"]]
        pairs, mean, fake, n = combine(files, "before")
        above, left = candidates(mean, fake)
        again, tested = seen_again(files)
        row = {
            "patient": patient,
            "seizures": len(files),
            "pairs": len(pairs),
            "beats_before": n,
            "above_chance": int(above.sum()),
            "too_early": int((above & ~left).sum()),
            "candidates": int(left.sum()),
            "candidate_pairs": " ".join(np.array(pairs)[left]),
            "tested_again": tested,
            "seen_again": len(again),
            # the strictest group: seen again, and still a candidate with all recordings combined
            "passed_both": " ".join(p for p in np.array(pairs)[left] if p in again),
        }
        pair_b, mean_b, fake_b, n_b = combine(files, "matched_before") or (None, None, None, 0)
        row["matched_beats"] = n_b
        if n_b:
            pair_d, mean_d, fake_d, _ = combine(files, "matched_during")
            assert pair_b == pair_d
            clean = ~locked_too_early(mean_b, fake_b) & ~locked_too_early(mean_d, fake_d)
            change = compare_to_fake((mean_d - mean_b)[clean], (fake_d - fake_b)[:, clean], HEP_S)
            row |= {
                "clean_pairs": int(clean.sum()),
                "power_before": np.mean(locked_power(mean_b, fake_b, HEP_S)[clean]),
                "power_during": np.mean(locked_power(mean_d, fake_d, HEP_S)[clean]),
                "pairs_changed": int((change["p"] < 0.05).sum()),
                "smallest_visible_uV": np.median(change["limit"] * (fake_d - fake_b)[:, clean].std(0)),
            }
        rows.append(row)
    table = pd.DataFrame(rows)
    table.round(3).to_csv(REPO / "tables" / "hep-by-patient.csv", index=False)
    print("\n", table.round(1).to_string(index=False))

    print(f"\nquestion 1: {(table['candidates'] > 0).sum()} of {len(table)} patients have a candidate pair")
    print(f"  {table['candidates'].sum()} candidate pairs of {table['pairs'].sum()}; {table['too_early'].sum()} more were too early")
    print(f"  seen again in another recording: {table['seen_again'].sum()} of {table['tested_again'].sum()} (chance: 2.5 %)")
    both = table.dropna(subset=["power_before"])
    change = both["power_during"] - both["power_before"]
    print(f"  passed both rules: {table.loc[table['passed_both'] != '', ['patient', 'passed_both']].to_string(index=False, header=False)}")
    print(f"question 2: {len(both)} patients with at least {MIN_MATCHED} matched beats")
    print(f"  heart-locked power goes up in {(change > 0).sum()}, median change {change.median():.0f} uv^2")
    print(f"  deciding test, wilcoxon p = {stats.wilcoxon(change).pvalue:.2f}")
    print(f"  patients with at least one changed pair: {(both['pairs_changed'] > 0).sum()} (about {0.05 * len(both):.0f} expected by chance)")
    print(f"  smallest change that could be seen in a typical pair: {both['smallest_visible_uV'].median():.0f} uv")
    draw(table)


def draw(table: pd.DataFrame) -> None:
    """left: what the pairs that beat chance turned out to be. right: the pairs that passed both rules."""
    passed = [(r.patient, p) for r in table.itertuples() for p in r.passed_both.split()]
    fig = plt.figure(figsize=(12, 6), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1, 1.4])
    ax = left.subplots()
    y = np.arange(len(table))
    ax.barh(y, table["too_early"], color="0.8", label="too early: likely pulse or leaked ECG")
    ax.barh(y, table["candidates"], left=table["too_early"], color="black", label="possible response")
    ax.set_yticks(y, table["patient"])
    ax.invert_yaxis()
    ax.set_xlabel("Electrode pairs that follow the heart more than chance")
    ax.legend(frameon=False, loc="lower right")
    if passed:
        axes = right.subplots(int(np.ceil(len(passed) / 2)), 2, sharex=True, squeeze=False).ravel()
        for ax in axes[len(passed) :]:
            ax.set_visible(False)
        for ax, (patient, pair) in zip(axes, passed):
            files = [np.load(f) for f in sorted(KEEP.glob(f"{patient}-run-*.npz"))]
            for style, f in zip(("-", "--", ":"), [f for f in files if pair in f["pairs"]]):
                row = list(f["pairs"]).index(pair)
                ax.plot(epoch_times() * 1000, f["before_mean"][row], color="black", ls=style, lw=1)
            ax.axvspan(HEP_S[0] * 1000, HEP_S[1] * 1000, color="0.93", lw=0)
            ax.axvline(0, color="0.6", lw=0.6)
            ax.set_title(f"{patient} {pair}")
            ax.set_ylabel("Average (µV)")
            ax.set_xlabel("Time from heartbeat (ms)")
        right.suptitle("Pairs that passed both rules (one line per recording, shaded = where a response is looked for)", fontsize=9)
    fig.savefig(KEEP.parent / "hep-all-patients.png", dpi=150)


if __name__ == "__main__":
    main()
