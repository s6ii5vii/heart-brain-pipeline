"""step 2: heartbeat-evoked potentials (hep) for pt1.

before: the minute before each of the four seizures, combined.
during: seizure 4 only, the one seizure with a readable ecg throughout.

run from the repo root:
    python scripts/run-hep.py
the first run downloads about 510 mb. outputs go to ./outputs/ (git-ignored).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hbp.ecg import GOOD_BEAT, beat_quality, detect_r_peaks, fix_polarity, get_ecg  # noqa: E402
from hbp.hep import (  # noqa: E402
    HEP_S,
    SPIKE_S,
    average,
    bipolar_pairs,
    compare_to_fake,
    cut,
    ecg_likeness,
    epoch_times,
    heartbeat_locked,
    locked_too_early,
    prepare,
    similarity,
    subtract_neighbours,
)
from hbp.load import get_pt1_seizure, good_brain_channels, load_raw, seizure_times  # noqa: E402

BASELINE_S = 60.0       # length of the pre-seizure window, ending at onset
CLEAN_SEIZURE = 4       # the only one with enough readable beats during the seizure
N_FAKE = 1000           # sets of fake beats


def analyse_seizure(number: int) -> tuple[dict, list[str], list[str]]:
    """averages around good beats before (and, for the clean seizure, during) one seizure."""
    paths = get_pt1_seizure(number)
    raw = load_raw(paths["ieeg.vhdr"])
    sfreq = raw.info["sfreq"]
    onset, offset = seizure_times(paths["events.tsv"])
    start = max(0.0, onset - BASELINE_S)

    ecg, _ = fix_polarity(get_ecg(raw), sfreq)
    r_peaks = detect_r_peaks(ecg, sfreq)
    score = beat_quality(ecg, r_peaks, sfreq, t_ref=(start, onset))
    beats = r_peaks[score >= GOOD_BEAT] / sfreq

    names = good_brain_channels(paths["channels.tsv"])
    pairs = bipolar_pairs(names)
    single = prepare(raw.get_data(picks=names) * 1e6, sfreq)  # volts -> microvolts
    paired = subtract_neighbours(single, names, pairs)
    ecg_slow = prepare(ecg, sfreq)

    windows = {"before": (start, onset)}
    if number == CLEAN_SEIZURE:
        windows["during"] = (onset, offset)
    out = {}
    for name, (a, b) in windows.items():
        inside = beats[(beats >= a) & (beats < b)]
        out[name] = {
            "n": len(inside),
            "single": heartbeat_locked(single, inside, N_FAKE),
            "paired": heartbeat_locked(paired, inside, N_FAKE),
            "ecg": average(cut(ecg_slow, inside), np.array([np.inf]))[0],
        }
        print(f"seizure {number}, {name}: {len(inside)} good beats")
    return out, names, [f"{a}-{b}" for a, b in pairs]


def combine(parts: list[dict]) -> dict:
    """one average from several recordings, each counted by its number of beats."""
    n = np.array([p["n"] for p in parts], float)
    share = n / n.sum()
    out = {"n": int(n.sum()), "ecg": np.tensordot(share, np.stack([p["ecg"] for p in parts]), 1)}
    for kind in ("single", "paired"):
        out[kind] = {k: np.tensordot(share, np.stack([p[kind][k] for p in parts]), 1) for k in ("mean", "fake")}
    return out


def subtract(during: dict, before: dict) -> dict:
    """during minus before, for the real averages and for every fake set."""
    out = {"n": during["n"] + before["n"], "ecg": during["ecg"] - before["ecg"]}
    for kind in ("single", "paired"):
        out[kind] = {k: during[kind][k] - before[kind][k] for k in ("mean", "fake")}
    return out


def main() -> None:
    out = Path("outputs")
    out.mkdir(exist_ok=True)

    runs = {}
    for number in (1, 2, 3, 4):
        runs[number], names, pairs = analyse_seizure(number)
    conditions = {
        "before (all four seizures)": combine([runs[n]["before"] for n in runs]),
        "before (seizure 4)": runs[CLEAN_SEIZURE]["before"],
        "during (seizure 4)": runs[CLEAN_SEIZURE]["during"],
    }
    conditions["during minus before (seizure 4)"] = subtract(
        conditions["during (seizure 4)"], conditions["before (seizure 4)"]
    )

    checks, details = [], []
    for condition, res in conditions.items():
        for kind, labels in (("single", names), ("paired", pairs)):
            mean, fake = res[kind]["mean"], res[kind]["fake"]
            spike, hep = compare_to_fake(mean, fake, SPIKE_S), compare_to_fake(mean, fake, HEP_S)
            above, early = hep["p"] < 0.05, locked_too_early(mean, fake)
            t = epoch_times()
            in_hep = (t >= HEP_S[0]) & (t <= HEP_S[1])
            smallest = np.median(hep["limit"] * fake.std(axis=0)[:, in_hep])
            checks.append(
                {
                    "condition": condition,
                    "signals": kind,
                    "n_beats": res["n"],
                    "n_signals": len(labels),
                    "similarity_at_spike": similarity(mean, SPIKE_S),
                    "similarity_fake_95pct": np.quantile([similarity(f, SPIKE_S) for f in fake[:200]], 0.95),
                    "n_with_spike": int((spike["p"] < 0.05).sum()),
                    "n_above_chance": int(above.sum()),
                    "n_of_those_too_early": int((above & early).sum()),
                    "n_left": int((above & ~early).sum()),
                    "largest_hep_z": hep["peak_z"].max(),
                    "hep_z_needed": hep["limit"],
                    "smallest_visible_uV": smallest,
                }
            )
            if kind == "paired":
                details.append(
                    pd.DataFrame(
                        {
                            "condition": condition,
                            "pair": labels,
                            "spike_z": spike["peak_z"],
                            "spike_p": spike["p"],
                            "hep_z": hep["peak_z"],
                            "hep_p": hep["p"],
                            "too_early": early,
                            "height_uV": np.ptp(mean, axis=1),
                            "ecg_likeness_in_hep_window": ecg_likeness(mean, res["ecg"], HEP_S),
                        }
                    )
                )
    checks = pd.DataFrame(checks)
    checks.to_csv(out / "hep-checks.csv", index=False)
    pd.concat(details).to_csv(out / "hep-by-pair.csv", index=False)
    print("\n", checks.round(2).to_string(index=False))

    t = epoch_times() * 1000.0
    # figure 1: what do the channels share around a heartbeat, and does subtracting neighbours remove it?
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex=True, sharey="row")
    for col, condition in enumerate(("before (seizure 4)", "during (seizure 4)")):
        res = conditions[condition]
        axes[0, col].plot(t, res["ecg"], color="black", lw=1.2)
        axes[0, col].set_title(f"{condition}, {res['n']} beats\nECG")
        axes[1, col].plot(t, res["single"]["mean"].T, color="black", lw=0.4, alpha=0.4)
        axes[1, col].set_title(f"{len(names)} brain channels, original reference")
        axes[2, col].plot(t, res["paired"]["mean"].T, color="black", lw=0.4, alpha=0.4)
        axes[2, col].set_title(f"{len(pairs)} neighbour pairs")
        axes[2, col].set_xlabel("Time from heartbeat (ms)")
        for ax in axes[:, col]:
            ax.axvline(0, color="gray", lw=0.6, ls="--")
    for ax in axes[:, 0]:
        ax.set_ylabel("Average (µV)")
    axes[1, 0].set_ylim(-300, 300)
    axes[2, 0].set_ylim(-300, 300)
    fig.tight_layout()
    fig.savefig(out / "hep-shared-signal.png", dpi=150)

    # figure 2: is any neighbour pair above chance? one line per pair, in z
    fig, axes = plt.subplots(4, 1, figsize=(10, 11), sharex=True)
    shown = ("before (all four seizures)", "during (seizure 4)", "during minus before (seizure 4)")
    for ax, condition in zip(axes, shown):
        res = conditions[condition]
        hep = compare_to_fake(res["paired"]["mean"], res["paired"]["fake"], HEP_S)
        ax.axvspan(HEP_S[0] * 1000, HEP_S[1] * 1000, color="0.92", lw=0)
        above, early = hep["p"] < 0.05, locked_too_early(res["paired"]["mean"], res["paired"]["fake"])
        for z, a, e in zip(hep["z"], above, early):
            style = {"color": "0.75", "lw": 0.4} if not a else {"color": "black", "lw": 0.8, "ls": "--" if e else "-"}
            ax.plot(t, z, **style)
        for sign in (-1, 1):
            ax.axhline(sign * hep["limit"], color="black", lw=0.8, ls=":")
        ax.set_title(
            f"{condition}, {res['n']} beats: {above.sum()} of {len(pairs)} pairs above chance, "
            f"{(above & early).sum()} of them too early (dashed)"
        )
        ax.set_ylabel("Size vs chance (z)")
        ax.set_ylim(-13, 13)
    # last panel: the strongest pair, to show what the pulse looks like
    before, during = conditions["before (seizure 4)"], conditions["during (seizure 4)"]
    top = int(np.argmax(compare_to_fake(before["paired"]["mean"], before["paired"]["fake"], HEP_S)["peak_z"]))
    axes[-1].plot(t, before["paired"]["mean"][top], color="black", lw=1.2, label="before")
    axes[-1].plot(t, during["paired"]["mean"][top], color="black", lw=1.2, ls=":", label="during")
    axes[-1].legend(frameon=False, loc="lower right")
    axes[-1].set_title(f"strongest pair, {pairs[top]}, in seizure 4: the same smooth wave before and during")
    axes[-1].set_ylabel("Average (µV)")
    axes[-1].set_xlabel("Time from heartbeat (ms); shaded = where a response is looked for, dotted = chance limit")
    fig.tight_layout()
    fig.savefig(out / "hep-vs-chance.png", dpi=150)
    print("\nSaved: hep-checks.csv, hep-by-pair.csv, hep-shared-signal.png, hep-vs-chance.png in outputs/")


if __name__ == "__main__":
    main()
