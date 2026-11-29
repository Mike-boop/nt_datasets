"""simon2024 adaptor on synthetic Preprocessed/Processed .mat files."""
import numpy as np
import pytest
from scipy.io import savemat
from scipy.signal import butter, sosfilt

from cnsp_datasets.datasets.simon2024 import adaptor as A

NAMES = ["2_MD.", "1_SF.", "3_MC."]  # presentation order of subject 1
TRIALS = [4, 9, 17]


def _struct(fields: dict) -> np.ndarray:
    """MATLAB 1 x n struct array from equal-length field lists."""
    n = len(next(iter(fields.values())))
    out = np.empty((1, n), dtype=[(k, object) for k in fields])
    for k, values in fields.items():
        for i, v in enumerate(values):
            out[0, i][k] = v
    return out


@pytest.fixture
def download(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "Preprocessed").mkdir()
    (tmp_path / "Processed").mkdir()
    eeg = [rng.standard_normal((64, A.TRIAL_S * A.EEG_FS)).astype(np.float32) * 5 for _ in NAMES]
    eeg[1][3, A.START_S * A.EEG_FS] = 1000.0  # marks the first sample of the trial (5 s)
    info = {"subject": 1.0, "EEG_fs": float(A.EEG_FS), "sound_fs": 48000.0}
    data = _struct({"TargetType": NAMES, "EEG": eeg, "Engagement": [50.0] * 3, "Familiarity": [10.0] * 3,
                    "Trial": [1.0] * 3})
    savemat(tmp_path / "Preprocessed" / "S1_preprocessed.mat", {"Data": {"info": info, "data": data}})
    for code, (stem, _, _) in A.CATEGORIES.items():
        rows = [(n, t) for n, t in zip(NAMES, TRIALS) if n[2:4] == code] or [("4_" + code + ".", 30)]
        # two participants: subject 1 and an unrelated one (2) whose envelope copy must be ignored
        fields = {"Participant": [], "Trial": [], "Audio_Name": [], "Audio_Envelope": [], "EEG_processed": []}
        for p in (2, 1):
            for n, t in rows:
                fields["Participant"].append(float(p))
                fields["Trial"].append(float(t))
                fields["Audio_Name"].append(n)
                fields["Audio_Envelope"].append(np.full(A.N_ENV, float(p) + int(n[0]) / 10))
                fields["EEG_processed"].append(np.zeros((2, 2)))
        savemat(tmp_path / "Processed" / f"Data_{stem}.mat", {f"Data_{stem}": _struct(fields)})
    return tmp_path


def test_records(download):
    recs = list(A.Simon2024Adaptor(download_dir=str(download), envelope_phase="shipped").parse())
    assert [r.trial for r in recs] == TRIALS
    assert [r.condition for r in recs] == ["MD", "SF", "MC"]
    assert [r.task for r in recs] == ["music_listening", "foreign_speech", "music_listening"]
    assert recs[0].factors == {"category": "music", "language": "native", "lyrics": True, "item": 2}
    assert recs[1].stimulus[0].name == "SF_1" and recs[1].stimulus[0].feature_name == "envelope"
    stim = recs[1].stimulus[0].data_fn()
    assert stim["fs"] == A.ENV_FS and stim["data"].shape == (1, A.N_ENV)
    np.testing.assert_allclose(stim["data"], 1.1)  # participant 1's copy, not participant 2's
    raw = recs[1].neural_data
    assert raw.info["sfreq"] == A.EEG_FS and raw.n_times == (A.TRIAL_S - A.START_S) * A.EEG_FS
    assert raw.ch_names == A.CHANNELS and raw.get_montage() is not None
    assert raw.get_data()[3, 0] == pytest.approx(1000e-6)  # µV -> V, trial starts at 5 s


def test_zero_phase_default(download):
    recs = list(A.Simon2024Adaptor(download_dir=str(download)).parse())
    x = np.zeros(A.N_ENV)
    x[A.N_ENV // 2] = 1
    sos = butter(5, [0.5, 8], "bandpass", fs=A.ENV_FS, output="sos")  # mirrors the authors' forward filter
    y = A.zero_phase(sosfilt(sos, x))  # the shipped (causal) envelope of an impulse, made zero-phase
    assert np.argmax(np.abs(y)) == A.N_ENV // 2
    np.testing.assert_allclose(y[A.N_ENV // 2 - 300:A.N_ENV // 2], y[A.N_ENV // 2 + 300:A.N_ENV // 2:-1], atol=1e-6)
    np.testing.assert_allclose(recs[0].stimulus[0].data_fn()["data"][0], A.zero_phase(np.full(A.N_ENV, 1.2)),
                               rtol=1e-5, atol=1e-7)  # default applied (subject 1, item 2)


def test_bad_option(download):
    with pytest.raises(ValueError):
        A.Simon2024Adaptor(download_dir=str(download), envelope_phase="none")
