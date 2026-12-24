"""Load the pt1 seizure recordings (MNE sample or OpenNeuro) and their BIDS seizure events."""
from __future__ import annotations

from pathlib import Path

import mne
import pandas as pd
import pooch

OPENNEURO = "https://s3.amazonaws.com/openneuro.org/ds003029"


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


def get_pt1_seizure(number: int) -> dict[str, Path]:
    """Download (once) one of pt1's four seizures from OpenNeuro ds003029; return its file paths.

    Files are kept in MNE's data folder (usually ~/mne_data). Seizure 1 is the same
    recording as the MNE sample. Each seizure is 105-145 MB.
    """
    if number not in (1, 2, 3, 4):
        raise ValueError("pt1 has seizures 1 to 4")
    folder = "sub-pt01/ses-presurgery/ieeg"
    root = Path(mne.get_config("MNE_DATA") or Path.home() / "mne_data") / "ds003029" / folder
    paths = {}
    for part in ("ieeg.vhdr", "ieeg.vmrk", "ieeg.eeg", "events.tsv", "channels.tsv"):
        name = f"sub-pt01_ses-presurgery_task-ictal_acq-ecog_run-0{number}_{part}"
        if not (root / name).exists():
            pooch.retrieve(f"{OPENNEURO}/{folder}/{name}", known_hash=None, fname=name, path=root)
        paths[part] = root / name
    return paths


def good_brain_channels(channels_tsv: Path) -> list[str]:
    """Names of the ECoG channels that the dataset's authors marked as good."""
    ch = pd.read_csv(channels_tsv, sep="\t", keep_default_na=False)
    return ch.loc[(ch["type"] == "ECOG") & (ch["status"] == "good"), "name"].tolist()


def seizure_times(events_tsv: Path) -> tuple[float, float]:
    """Return (onset_s, offset_s) from the BIDS events file.

    Labels differ between recordings ("onset", "definite onset", "AD1-3 onset"),
    so any label that contains the word is accepted, but there must be exactly one.
    """
    ev = pd.read_csv(events_tsv, sep="\t")
    times = []
    for word in ("onset", "offset"):
        hits = ev.loc[ev["trial_type"].str.contains(rf"\b{word}\b", case=False, na=False), "onset"]
        if len(hits) != 1:
            raise ValueError(f"expected one '{word}' event in {events_tsv}, found {len(hits)}")
        times.append(float(hits.iloc[0]))
    return times[0], times[1]
