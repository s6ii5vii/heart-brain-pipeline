"""checks on event labels and file reading, copied from how the hospitals really write them."""
import numpy as np
import pytest

from hbp.load import seizure_times
from hbp.openneuro import ecg_names, stream_channels


@pytest.mark.parametrize(
    "events, expected",
    [
        ([(76, "onset"), (162, "offset")], (76, 162)),
        ([(151, "Onset"), (269, "OFFSET"), (639, "Offset")], (151, 269)),
        ([(90, "EEG onset"), (98, "clinical onset"), (200, "offset")], (90, 200)),
        ([(55, "* poss r onset"), (60, "SZ EVENT # (PB SZ)"), (334, "Z ELECTROGRAPHIC END")], (60, 334)),
        ([(0, "Segment: REC START BP REF"), (68, "start"), (168, "end")], (68, 168)),
        ([(60, "eeg sz start"), (91, "eeg sz end")], (60, 91)),
    ],
)
def test_start_and_end_are_found(tmp_path, events, expected):
    file = tmp_path / "events.tsv"
    file.write_text("onset\ttrial_type\n" + "".join(f"{t}\t{label}\n" for t, label in events))
    assert seizure_times(file) == expected


def test_missing_end_is_an_error_not_a_guess(tmp_path):
    file = tmp_path / "events.tsv"
    file.write_text("onset\ttrial_type\n59\tSZ EVENT # (PB SZ)\n")
    with pytest.raises(ValueError, match="no clear seizure end"):
        seizure_times(file)


def test_ecg_channels_are_recognised():
    assert ecg_names(["G1", "EKG1", "EKG2"]) == ["EKG1", "EKG2"]
    assert ecg_names(["ECGL", "ECGR", "AD1"]) == ["ECGL", "ECGR"]
    assert ecg_names(["G1", "DC01"]) == []


def test_only_the_wanted_channels_are_read(tmp_path):
    data = np.arange(50_000 * 3, dtype="<f4").reshape(-1, 3)
    file = tmp_path / "x.eeg"
    file.write_bytes(data.tobytes())
    out = stream_channels(file.as_uri(), ["A", "EKG1", "B"], ["EKG1"])
    assert np.array_equal(out[0], data[:, 1])
