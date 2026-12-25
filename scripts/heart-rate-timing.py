"""step 5: does the heart speed up before, at or after the start of the seizure in the brain?

rules, fixed before looking at any result:
- only seizures whose start in the brain is clearly labelled, with a readable usual heart
  rate and at least 70 % readable seconds from 20 s before to 30 s after the start.
- deciding test: is the heart rate 10 to 3 s before the start already above usual?
  (the last 3 s are left out because smoothing lets the seizure leak into them.)
  one number per patient, wilcoxon test.
- the delay: first second when the heart rate is at least 10 bpm and 3 spreads above usual
  for 5 s. one number per patient (median of their seizures).
- the same rule is run 40 s earlier, where nothing should happen, to count false finds.

run from the repo root:
    python scripts/heart-rate-timing.py
the heart rates are stored in tables/heart-rate-traces.csv, so nothing is downloaded.
delete that file to rebuild it from openneuro (reads about 7 gb, keeps nothing on disk).
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from hbp.ecg import beat_quality, detect_r_peaks, fix_polarity  # noqa: E402
from hbp.load import brain_onset  # noqa: E402
from hbp.openneuro import ecg_names, list_seizures, read_header, stream_channels  # noqa: E402
from hbp.timing import SECONDS, find_rise, heart_rate_trace, readable, usual  # noqa: E402

TRACES = REPO / "tables" / "heart-rate-traces.csv"


def one_trace(name: str, parts: dict[str, str]) -> tuple[str, np.ndarray | None, str]:
    """heart rate around the start of one seizure, or the reason why there is none."""
    try:
        onset = brain_onset(parts["events.tsv"])
        names, sfreq = read_header(parts["ieeg.vhdr"])
        leads = ecg_names(names)
        if not leads:
            raise ValueError("no ecg channel")
        signal = stream_channels(parts["ieeg.eeg"], names, leads)
        ecg = signal[0] - signal[1] if len(leads) == 2 else signal[0]
        calm = (max(0.0, onset - 60.0), onset)
        ecg, _ = fix_polarity(ecg - np.median(ecg), sfreq, t_ref=calm)
        r_peaks = detect_r_peaks(ecg, sfreq)
        return name, heart_rate_trace(r_peaks, beat_quality(ecg, r_peaks, sfreq, calm), sfreq, onset), ""
    except Exception as problem:  # one bad file must not stop the others
        return name, None, str(problem) or type(problem).__name__


def build() -> None:
    """read every recording once and store one heart rate per second and seizure."""
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda item: one_trace(*item), list_seizures().items()))
    print(pd.Series([why for _, _, why in results if why]).value_counts().to_string(), "\n")
    table = pd.DataFrame({name: trace for name, trace, _ in results if trace is not None}, index=SECONDS)
    table.index.name = "second"
    table.round(1).to_csv(TRACES)


def median_with_range(values: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """median and its 95 % confidence interval, by drawing the patients again 10,000 times."""
    rng = np.random.default_rng(seed)
    draws = np.median(rng.choice(values, (10_000, len(values))), axis=1)
    return float(np.median(values)), *np.quantile(draws, [0.025, 0.975])


def main() -> None:
    if not TRACES.exists():
        build()
    traces = pd.read_csv(TRACES, index_col="second")
    rows, change = [], {}
    for name in traces:
        trace = traces[name].to_numpy()
        middle, spread = usual(trace)
        if np.isnan(middle) or readable(trace, -20, 30) < 0.7 or readable(trace, -10, -2) < 0.5:
            continue
        change[name] = trace - middle
        just_before = trace[(SECONDS >= -10) & (SECONDS <= -3)]
        control = np.isfinite(usual(trace, -40)[0]) and readable(trace, -60, -40) >= 0.7
        rows.append(
            {
                "seizure": name,
                "patient": name.split()[0],
                "usual_bpm": middle,
                "just_before_bpm": np.nanmean(just_before) - middle,
                "rise_s": find_rise(trace),
                "control": control,
                "control_found": control and np.isfinite(find_rise(trace, shift=-40, stop=0)),
            }
        )
    table = pd.DataFrame(rows)
    table.round(2).to_csv(REPO / "tables" / "heart-rate-timing.csv", index=False)
    print(table.round(1).to_string(index=False))

    patients = table.groupby("patient")
    before = patients["just_before_bpm"].mean()
    half = stats.t.ppf(0.975, len(before) - 1) * before.std() / np.sqrt(len(before))
    print(f"\n{len(traces.columns)} seizures with a clear start and an ecg, {len(table)} readable enough, {len(before)} patients")
    print(f"just before the start: {before.mean():+.1f} bpm (95 % confidence interval {before.mean() - half:.1f} to {before.mean() + half:.1f})")
    print(f"  above usual in {(before > 0).sum()} of {len(before)} patients, deciding test: wilcoxon p = {stats.wilcoxon(before).pvalue:.3f}")
    rise = table["rise_s"]
    print(f"a rise was found in {rise.notna().sum()} of {len(table)} seizures: {(rise < 0).sum()} before the start, {(rise >= 0).sum()} at or after it")
    print(f"  same rule 40 s earlier: {table['control_found'].sum()} found in {table['control'].sum()} seizures")
    delay = patients["rise_s"].median().dropna()
    print("delay per patient: median %.0f s after the start (95 %% confidence interval %.0f to %.0f), %d patients" % (*median_with_range(delay.to_numpy()), len(delay)))

    early = delay[delay < 0].index
    rest = before.drop(early)
    print(f"early risers: {', '.join(early)} ({(table.loc[table['patient'].isin(early), 'rise_s'] < 0).sum()} of {table['patient'].isin(early).sum()} of their seizures)")
    print(f"  without them, just before the start: {rest.mean():+.1f} bpm in {len(rest)} patients")

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), sharex=True, height_ratios=[1.5, 1], layout="constrained")
    per_patient = pd.DataFrame(change).T.groupby(lambda s: s.split()[0]).mean()
    show = (SECONDS >= -60) & (SECONDS <= 60)
    for row in per_patient.to_numpy():
        top.plot(SECONDS[show], row[show], color="0.75", lw=0.8)
    n = per_patient.notna().sum()
    mean, error = per_patient.mean(), per_patient.std() / np.sqrt(n) * stats.t.ppf(0.975, np.maximum(n - 1, 1))
    top.fill_between(SECONDS[show], (mean - error)[show], (mean + error)[show], color="0.45", alpha=0.5, lw=0, label="95 % confidence interval")
    top.plot(SECONDS[show], mean[show], color="black", lw=2.2, label=f"average of {len(per_patient)} patients")
    top.axhline(0, color="0.5", lw=0.6)
    top.set_ylabel("Change from usual heart rate (bpm)")
    top.legend(frameon=False, loc="upper left")
    order = delay.sort_values(ascending=False).index
    for y, patient in enumerate(order):
        values = table.loc[table["patient"] == patient, "rise_s"].dropna()
        bottom.plot(values, [y] * len(values), "o", color="0.6", ms=4)
        bottom.plot(delay[patient], y, "|", color="black", ms=11, mew=2)
    bottom.set_yticks(range(len(order)), order, fontsize=7)
    bottom.set_xlabel("Seconds from the start of the seizure in the brain")
    bottom.set_title("When the heart rate starts to rise (dots = seizures, bar = patient's median)", fontsize=10)
    for ax in (top, bottom):
        ax.axvline(0, color="black", lw=0.8, ls="--")
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    fig.savefig(out / "heart-rate-timing.png", dpi=150)


if __name__ == "__main__":
    main()
