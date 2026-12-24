"""read parts of openneuro ds003029 straight from the web, without keeping whole recordings."""
from __future__ import annotations

import json
import re
import urllib.request

import numpy as np

DATASET = "ds003029"
API = "https://openneuro.org/crn/graphql"


def list_seizures() -> dict[str, dict[str, str]]:
    """web addresses of every seizure recording: {"sub-pt01 run-01": {"ieeg.eeg": address, ...}}.

    asks openneuro for the file list of the newest version, so files that were only in
    older versions are left out.
    """
    query = '{ dataset(id: "%s") { latestSnapshot { files(recursive: true) { filename size } } } }' % DATASET
    request = urllib.request.Request(
        API, data=json.dumps({"query": query}).encode(), headers={"content-type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as answer:
        files = json.load(answer)["data"]["dataset"]["latestSnapshot"]["files"]
    out: dict[str, dict[str, str]] = {}
    for file in files:
        found = re.search(r"/(sub-[^_/]+)_[^/]*task-ictal_[^/]*(run-\d+)_(\w+\.\w+)$", file["filename"])
        if found:
            address = f"https://s3.amazonaws.com/openneuro.org/{DATASET}/{file['filename']}"
            out.setdefault(f"{found[1]} {found[2]}", {})[found[3]] = address
    return {name: parts for name, parts in sorted(out.items()) if "ieeg.eeg" in parts}


def read_header(address: str) -> tuple[list[str], float]:
    """channel names (in file order) and sampling rate from a brainvision header."""
    with urllib.request.urlopen(address, timeout=60) as answer:
        text = answer.read().decode("utf-8", "replace")
    if "IEEE_FLOAT_32" not in text or "DataOrientation=MULTIPLEXED" not in text:
        raise ValueError("unexpected file format")
    names = [m[1] for m in re.finditer(r"^Ch\d+=([^,\r\n]*)", text, re.MULTILINE)]
    interval_us = float(re.search(r"^SamplingInterval=([\d.]+)", text, re.MULTILINE)[1])
    return names, 1e6 / interval_us


def ecg_names(names: list[str]) -> list[str]:
    """the ecg channels: some hospitals write ekg1/ekg2, others ecgl/ecgr, one has a single ekg."""
    return [n for n in names if re.fullmatch(r"E[KC]G\w*", n, re.IGNORECASE)][:2]


def stream_channels(address: str, names: list[str], wanted: list[str]) -> np.ndarray:
    """read only the wanted channels of a recording (rows = channels).

    all channels are mixed together in the file, so every byte has to be read once, but only
    the wanted columns are kept. nothing is written to disk.
    """
    columns = [names.index(w) for w in wanted]
    row_bytes = 4 * len(names)
    kept, left = [], b""
    with urllib.request.urlopen(address, timeout=60) as answer:
        while block := answer.read(row_bytes * 20_000):
            block = left + block
            whole = len(block) // row_bytes * row_bytes
            left = block[whole:]
            kept.append(np.frombuffer(block[:whole], "<f4").reshape(-1, len(names))[:, columns].copy())
    if not kept or left:
        raise ValueError("recording is empty or cut short")
    return np.concatenate(kept).T.astype(float)
