"""step 3b: does heart rate rise during a seizure, across patients?

uses tables/clean-ecg.csv, so it runs in a second and downloads nothing.
run from the repo root:
    python scripts/heart-rate-change.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    table = pd.read_csv(REPO / "tables" / "clean-ecg.csv")
    usable = table[table["usable"]]
    # one value per patient: seizures of the same person are not independent
    patients = usable.groupby("patient")[["HR_before", "HR_during"]].mean()
    change = patients["HR_during"] - patients["HR_before"]
    n = len(change)
    half = stats.t.ppf(0.975, n - 1) * change.std() / np.sqrt(n)
    print(f"{len(usable)} seizures, {n} patients")
    print(f"heart rate rises in {(change > 0).sum()} of {n} patients")
    print(f"average change {change.mean():.0f} bpm (95 % confidence interval {change.mean() - half:.0f} to {change.mean() + half:.0f})")
    print(f"smallest {change.min():.0f}, largest {change.max():.0f} bpm; wilcoxon p = {stats.wilcoxon(change).pvalue:.1g}")

    fig, ax = plt.subplots(figsize=(6, 5))
    for before, during in patients.to_numpy():
        ax.plot([0, 1], [before, during], "o-", color="0.6", ms=4, lw=0.9)
    ax.plot([0, 1], patients.mean(), "s-", color="black", ms=7, lw=2.2, label="average")
    ax.set_xticks([0, 1], ["minute before", "during seizure"])
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel("Heart rate (beats per minute)")
    ax.set_title(f"Heart rate rises in {(change > 0).sum()} of {n} patients")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    fig.savefig(out / "heart-rate-change.png", dpi=150)


if __name__ == "__main__":
    main()
