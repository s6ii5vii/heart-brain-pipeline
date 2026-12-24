"""Load the MNE epilepsy ECoG recording and its BIDS seizure events."""
from __future__ import annotations

from pathlib import Path

import mne
import pandas as pd


def find_pt1_files() -> tuple[Path, Path]:
    """Download (once) the MNE epilepsy ECoG dataset; return (.vhdr, events.tsv) paths."""
    root = Path(mne.datasets.epilepsy_ecog.data_path())
    ieeg_dir = root / "sub-pt1" / "ses-presurgery" / "ieeg"
    vhdr = ieeg_dir / "sub-pt1_ses-presurgery_task-ictal_ieeg.vhdr"
    events = ieeg_dir / "sub-pt1_ses-presurgery_task-ictal_events.tsv"
    return vhdr, events


def load_raw(vhdr: Path) -> mne.io.BaseRaw:
    """Read the BrainVision recording (data stays on disk until needed)."""
    return mne.io.read_raw_brainvision(vhdr, preload=False, verbose="ERROR")


def seizure_times(events_tsv: Path) -> tuple[float, float]:
    """Return (onset_s, offset_s) from the BIDS events file."""
    ev = pd.read_csv(events_tsv, sep="\t")
    onset = float(ev.loc[ev["trial_type"] == "onset", "onset"].iloc[0])
    offset = float(ev.loc[ev["trial_type"] == "offset", "onset"].iloc[0])
    return onset, offset
