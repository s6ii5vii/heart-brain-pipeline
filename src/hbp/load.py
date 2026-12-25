"""Load the pt1 seizure recordings (MNE sample or OpenNeuro) and their BIDS seizure events."""
from __future__ import annotations

import re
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


START_WORDS = re.compile(r"\bonset\b|\bsz event\b|\bsz start\b|^start$|^sz$", re.IGNORECASE)
END_WORDS = re.compile(r"\boffset\b|\bsz end\b|\belectrographic end\b|\bseizure over\b|^end$", re.IGNORECASE)
NOT_START = re.compile(r"clinical|poss", re.IGNORECASE)


def seizure_times(events_tsv: Path | str) -> tuple[float, float]:
    """Return (onset_s, offset_s) from a BIDS events file (path or web address).

    Hospitals label the start and end in different ways ("onset", "SZ EVENT", "eeg sz start").
    The start is the first label in START_WORDS, skipping "clinical onset" (when symptoms show,
    which is later than the brain signal) and "possible" ones. The end is the first label in
    END_WORDS after that. If either is missing we stop instead of guessing.
    """
    ev = pd.read_csv(events_tsv, sep="\t").sort_values("onset")
    label = ev["trial_type"].astype(str).str.strip()
    starts = ev.loc[label.map(lambda x: bool(START_WORDS.search(x)) and not NOT_START.search(x)), "onset"]
    if starts.empty:
        raise ValueError("no clear seizure start")
    onset = float(starts.iloc[0])
    ends = ev.loc[label.map(lambda x: bool(END_WORDS.search(x))) & (ev["onset"] > onset), "onset"]
    if ends.empty:
        raise ValueError("no clear seizure end")
    return onset, float(ends.iloc[0])


BRAIN_START = re.compile(r"\bonset\b|\beeg sz start\b|^start$|\belectrographic ons", re.IGNORECASE)
NOT_BRAIN_START = re.compile(r"clinical|poss|\?", re.IGNORECASE)


def brain_onset(events_tsv: Path | str) -> float:
    """time (s) when the seizure starts in the brain signal, for questions about timing.

    stricter than seizure_times. it leaves out labels that may be seconds off:
    "sz event" (johns hopkins; it seems to mark a button press, and the brain onset is
    sometimes labelled later), a bare "sz", "clinical onset" and anything with a "?".
    """
    ev = pd.read_csv(events_tsv, sep="\t").sort_values("onset")
    label = ev["trial_type"].astype(str).str.strip()
    hits = ev.loc[label.map(lambda x: bool(BRAIN_START.search(x)) and not NOT_BRAIN_START.search(x)), "onset"]
    if hits.empty:
        raise ValueError("no label that clearly marks the start in the brain")
    return float(hits.iloc[0])
