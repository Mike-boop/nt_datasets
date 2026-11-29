"""polonenko2025 adaptor on a synthetic recording: provenance, and the RecordingRef of the continuous layout."""
import json

import mne
import numpy as np
import pandas as pd
import pytest
from scipy.signal import butter, sosfiltfilt

from cnsp_datasets.datasets.maddox_base.common import load_recording, load_trial
from cnsp_datasets.datasets.polonenko2025.adaptor import Polonenko2025Adaptor
from cnsp_datasets.standardise.clock import resample_on_audio_clock

FS = 10000
STARTS = (10000, 120000)  # S 1 samples (0-based)
TRIAL = 99802  # S 2 - S 1 samples: 20.04 ppm against the nominal 99800


@pytest.fixture
def download(tmp_path):
    eeg = tmp_path / "sub-01" / "eeg"
    eeg.mkdir(parents=True)
    x = sosfiltfilt(butter(8, 300, fs=FS, output="sos"), np.random.default_rng(0).standard_normal((2, 25 * FS)))
    raw = mne.io.RawArray(x * 1e-6, mne.create_info(["A1", "A2"], FS, "eeg"), verbose="ERROR")
    marks = [(s / FS, "S  1") for s in STARTS] + [((s + TRIAL) / FS, "S  2") for s in STARTS]
    raw.set_annotations(mne.Annotations([m[0] for m in marks], [0.0] * len(marks), [m[1] for m in marks]))
    vhdr = eeg / "sub-01_task-peakysnr_run-01_eeg.vhdr"
    mne.export.export_raw(vhdr, raw, fmt="brainvision", verbose="ERROR")
    files = {f"file_story{i}": "n/a" for i in range(2, 6)}
    pd.DataFrame([{"sample": s + 8, "trial_type": "speech", "snr": "clean",
                   "file_story1": "speech/alice/alice_001_peaky_diotic_regress.hdf5", **files} for s in STARTS]
                 ).to_csv(eeg / "sub-01_task-peakysnr_run-01_events.tsv", sep="\t", index=False)
    return tmp_path, str(vhdr)


def test_provenance_and_recording_ref(download):
    root, vhdr = download
    records = list(Polonenko2025Adaptor(str(root)).parse())
    assert [r.trial for r in records] == [1, 2]
    prov = json.loads(records[0].neural_data.info["description"])
    assert prov["alignment_method"] == "hw_trigger" and prov["drift_ppm"] == pytest.approx(20.04, abs=0.01)
    assert "(applied)" in prov["notes"]
    ref = records[1].recording
    assert ref.key == "sub-01_task-peakysnr_run-01_eeg.vhdr" and ref.run == 1 and ref.duration == 10.0
    assert ref.onset == pytest.approx((STARTS[1] + 8.1) / FS) and ref.drift == pytest.approx(20.04e-6, abs=1e-8)
    assert "(not applied)" in ref.provenance["notes"]


def test_whole_recording_matches_the_trial_cut(download):
    _, vhdr = download
    whole = load_recording(vhdr, 1000, boundaries=[150000])
    assert whole.n_times == 25000 and "EDGE boundary" in whole.annotations.description
    data = whole.get_data()
    read = lambda a, b: data[:, a:b]  # noqa: E731
    exact = load_trial(vhdr, STARTS[0], 10.0, 1000)  # whole-sample onset: decimation only, chunks change nothing
    assert np.allclose(exact.get_data(), data[:, 1000:11000], rtol=0, atol=1e-9 * np.abs(data).max())
    onset = STARTS[0] + 8.1  # S 1 + tube delay, with the run's drift: the default layout's trial
    trial = load_trial(vhdr, onset, 10.0, 1000, drift=20e-6).get_data()
    sliced = resample_on_audio_clock(read, whole.n_times, 1000.0, onset / 10, 10000, 20e-6)
    err = np.abs(trial - sliced).max() / np.abs(trial).max()
    assert err < 1e-2 and np.corrcoef(trial[0], sliced[0])[0, 1] > 0.9999
