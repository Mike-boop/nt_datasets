"""
polonenko2024, polonenko2026 and shan2024 on synthetic BrainVision recordings: the provenance of each trial, its
RecordingRef, and the continuous layout (ContinuousSink + reader, align="drift") against the per-trial cut.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
from scipy.signal import butter, sosfiltfilt

from cnsp_datasets import reader
from cnsp_datasets.datasets.maddox_base.common import TUBE_DELAY, bids_run, load_recording
from cnsp_datasets.datasets.polonenko2024.adaptor import Polonenko2024Adaptor
from cnsp_datasets.datasets.polonenko2026.adaptor import EP_PREAMP_GAIN, Polonenko2026Adaptor
from cnsp_datasets.datasets.shan2024.adaptor import Shan2024Adaptor
from cnsp_datasets.standardise.continuous_sink import ContinuousSink
from cnsp_datasets.standardise.trial_record import StimulusRecord
from tests.test_datasets.test_shan2024 import SCALP

FS = 10000


def _bits(values, widths):
    return [int(b) for v, w in zip(values, widths) for b in format(v, f"0{w}b")]


def _trial_markers(start, length, bits=()):
    """S 1 at `start`, the ID bits after it (S 4 = 0, S 8 = 1), S 2 at start + length (0-based samples)."""
    marks = [("Stimulus", "S  1", start)]
    marks += [("Stimulus", "S  8" if b else "S  4", start + 20 + 10 * i) for i, b in enumerate(bits)]
    return marks + ([("Stimulus", "S  2", start + length)] if length else [])


def _write_recording(vhdr, channels, seconds, markers, seed=0):
    """Band-limited EEG (< 300 Hz) in a BrainVision file, with the markers written into its .vmrk."""
    vhdr.parent.mkdir(parents=True, exist_ok=True)
    x = np.random.default_rng(seed).standard_normal((len(channels), int(seconds * FS)))
    x = sosfiltfilt(butter(8, 300, fs=FS, output="sos"), x) * 1e-5
    raw = mne.io.RawArray(x, mne.create_info(channels, FS, "eeg"), verbose="ERROR")
    mne.export.export_raw(vhdr, raw, fmt="brainvision", verbose="ERROR")
    vmrk = vhdr.with_suffix(".vmrk")
    n = sum(line.startswith("Mk") for line in vmrk.read_text().splitlines())
    with open(vmrk, "a") as f:
        for i, (kind, desc, sample) in enumerate(sorted(markers, key=lambda m: m[2]), n + 1):
            f.write(f"Mk{i}={kind},{desc},{sample + 1},1,0\n")
    return str(vhdr)


def _continuous(tmp_path, records):
    """Write the records in the continuous layout (dummy stimuli) and read their trials back with align='drift'."""
    sink = ContinuousSink(tmp_path / "cont", dataset_name="toy", default_task="speech_in_quiet",
                          adaptor_options={}, metadata={})
    for r in records:
        r.stimulus = [StimulusRecord("audio", f"s{r.subject}_{r.trial}", lambda: {
            "fs": 1000, "data": np.zeros((1, 100), np.float32)}, is_attended=True)]
        assert sink.save_record(r), sink.failed
    sink.finalize()
    assert not sink.failed, sink.failed
    return {(int(t.subject), t.trial): t for t in reader.DefaultSource(tmp_path / "cont", align="drift").iter_trials()}


def _check_slices(records, sliced):
    """Each sliced trial equals the per-trial cut (drift-corrected, 10 kHz grid) up to the 1 kHz re-interpolation."""
    assert sorted(sliced) == sorted((r.subject, r.trial) for r in records)
    for r in records:
        p = r.neural_data.get_data()
        q = sliced[r.subject, r.trial].neural_data_fn()
        assert q.ch_names == r.neural_data.ch_names and q.get_data().shape == p.shape
        err = np.abs(p - q.get_data()).max() / np.abs(p).max()
        assert err < 2e-2 and min(np.corrcoef(a, b)[0, 1] for a, b in zip(p, q.get_data())) > 0.9999
        prov = json.loads(q.info["description"])
        assert prov["alignment_method"] == "hw_trigger" and prov["cnsp_align"] == "drift"
        assert "(not applied)" in prov["notes"]  # the file is not drift-corrected; the slice applies it


def _check_provenance(record, ppm, per):
    """The per-trial provenance (drift applied) and the RecordingRef's (drift recorded, not applied)."""
    prov = json.loads(record.neural_data.info["description"])
    assert prov["alignment_method"] == "hw_trigger" and prov["trigger_type"].startswith("hardware")
    assert prov["drift_ppm"] == pytest.approx(ppm, abs=0.01) and prov["jitter_ms"] == 0.0
    assert f"drift per {per} from S 2 - S 1 (applied)" in prov["notes"]
    ref = record.recording
    assert ref.drift == pytest.approx(ppm * 1e-6, abs=1e-8) and "(not applied)" in ref.provenance["notes"]
    return prov


def test_bids_run():
    assert bids_run("/x/sub-03_task-MusicvsSpeech_run-02_eeg.vhdr") == 2
    assert bids_run("/x/sub-01_task-peakypitch_eeg.vhdr") == 1


# --- polonenko2024: one recording per subject, click trials skipped ------------------------------------------------

P24_STARTS = (10000, 120000, 230000)  # S 1 samples; the second trial is a click trial
P24_TYPES = ("male_low", "clicks_40", "female_high")


@pytest.fixture
def p24(tmp_path):
    marks = [m for s in P24_STARTS for m in _trial_markers(s, 99802)]  # 20.04 ppm against the nominal 99800
    vhdr = _write_recording(tmp_path / "dl/sub-01/eeg/sub-01_task-peakypitch_eeg.vhdr", ["A1", "A2"], 35, marks)
    pd.DataFrame({"sample": [s + 8 for s in P24_STARTS], "trial_type": P24_TYPES,
                  "stim_file": [f"{t}/{t}_00{i}_regress.hdf5" for i, t in enumerate(P24_TYPES)]}
                 ).to_csv(vhdr.replace("_eeg.vhdr", "_events.tsv"), sep="\t", index=False)
    return tmp_path, vhdr


def test_polonenko2024_records(p24):
    records = list(Polonenko2024Adaptor(str(p24[0] / "dl")).parse())
    assert [(r.trial, r.condition) for r in records] == [(1, "male-f0low"), (3, "female-f0high")]
    _check_provenance(records[0], 20.04, "recording")
    ref = records[1].recording
    assert ref.key == "sub-01_task-peakypitch_eeg.vhdr" and ref.run == 1 and ref.duration == 10.0
    assert ref.onset == pytest.approx((P24_STARTS[2] + TUBE_DELAY * FS) / FS)
    assert ref.data_fn().n_times == 35000


def test_polonenko2024_continuous_layout(p24, tmp_path):
    records = list(Polonenko2024Adaptor(str(p24[0] / "dl")).parse())
    _check_slices(records, _continuous(tmp_path, records))


def test_completeness_check_counts_recordings(p24, tmp_path):
    """data_campaign/scripts/run/check_counts.py: one neural file per recording is complete in this layout."""
    records = list(Polonenko2024Adaptor(str(p24[0] / "dl")).parse())
    _continuous(tmp_path, records)
    repo = Path(__file__).resolve().parents[2]
    script = repo / "data_campaign/scripts/run/check_counts.py"
    out = subprocess.run([sys.executable, "-I", str(script), "polonenko2024", str(p24[0] / "dl"), str(tmp_path / "cont")],
                         capture_output=True, text=True, env=dict(os.environ, CNSP_REPO=str(repo)), timeout=300)
    last = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr
    assert "records 2, table 2, neural files 1 (recordings 1)" in last and "-> OK" in last, last


# --- polonenko2026: runs with a pause, ID bits name the file, EP-PreAmp gain ---------------------------------------

P26_STARTS = (10000, 120000, 230000)  # the third crosses the pause at PAUSE: skipped
PAUSE = 300000


@pytest.fixture
def p26(tmp_path):
    widths = (2, 10, 10)
    fields = [(3, i, 4 + i) for i in range(len(P26_STARTS))]  # wizardofoz-original, trial i, token 4 + i
    marks = [m for s, f in zip(P26_STARTS, fields) for m in _trial_markers(s, 99801, _bits(f, widths))]  # 10.02 ppm
    marks.append(("New Segment", "", PAUSE))
    vhdr = _write_recording(tmp_path / "dl/sub-exp201/eeg/sub-exp201_task-f0s_run-02_eeg.vhdr",
                            ["FCzA1", "FCz", "A2"], 35, marks)
    # events.tsv names the file before the played one (token, not token + 1; notes.md section 3)
    pd.DataFrame({"trial_type": "stimulus_start", "audio": [f"wizardofoz_original_{f[2]:04d}.hdf5" for f in fields]}
                 ).to_csv(vhdr.replace("_eeg.vhdr", "_events.tsv"), sep="\t", index=False)
    return tmp_path, vhdr


def test_polonenko2026_records(p26):
    _, vhdr = p26
    records = list(Polonenko2026Adaptor(str(p26[0] / "dl")).parse())
    assert [(r.subject, r.trial, r.condition) for r in records] == [(201, 1, "f0s-wizardofoz-original"),
                                                                     (201, 2, "f0s-wizardofoz-original")]
    assert records[1].stimulus[0].name == "wizardofoz_original_0006"
    _check_provenance(records[0], 10.02, "run")
    ref = records[0].recording
    assert ref.key == "sub-exp201_task-f0s_run-02_eeg.vhdr" and ref.run == 2
    assert ref.onset == pytest.approx((P26_STARTS[0] + TUBE_DELAY * FS) / FS)
    whole = ref.data_fn()
    assert np.allclose(whole.get_data(), load_recording(vhdr, 1000).get_data() / EP_PREAMP_GAIN)  # gain divided out
    assert list(whole.annotations.description).count("BAD boundary") == 1  # the pause


def test_polonenko2026_continuous_layout(p26, tmp_path):
    records = list(Polonenko2026Adaptor(str(p26[0] / "dl")).parse())
    _check_slices(records, _continuous(tmp_path, records))
    ev = reader.read_events(tmp_path / "cont")
    assert set(ev.trial_type) == {"BAD boundary", "EDGE boundary"}


# --- shan2024: 34 channels with template positions; clicks and the 7-bit trials skipped ----------------------------

SHAN_TRIALS = ((10000, 1, 7), (135000, 0, 2), (140000, 8, 12))  # (S 1, type, clip): acoustic007, click, eng_aud012
SHAN_EXTRA = 270000  # an undocumented 7-bit trial after the experiment


@pytest.fixture
def shan(tmp_path):
    marks = [m for s, kind, clip in SHAN_TRIALS  # 25.04 ppm against the nominal 119800; the click trial has no S 2
             for m in _trial_markers(s, 119803 * (kind > 0), _bits((kind, clip), (4, 6)))]
    marks += _trial_markers(SHAN_EXTRA, 0, [1, 0, 1, 1, 0, 0, 1])
    vhdr = _write_recording(tmp_path / "dl/sub-05/eeg/sub-05_task-MusicvsSpeech_eeg.vhdr", SCALP + ["EP1", "EP2"],
                            28, marks)
    pd.DataFrame({"sample": [s for s, _, _ in SHAN_TRIALS]}
                 ).to_csv(vhdr.replace("_eeg.vhdr", "_events.tsv"), sep="\t", index=False)
    return tmp_path, vhdr


def test_shan2024_records(shan):
    records = list(Shan2024Adaptor(str(shan[0] / "dl")).parse())
    assert [(r.trial, r.condition, r.stimulus[0].name) for r in records] == [
        (1, "music-acoustic", "acoustic007"), (3, "speech-eng_aud", "eng_aud012")]
    prov = _check_provenance(records[0], 25.04, "recording")
    assert prov["positions"] == "template (MNE standard_1020; none for EP1, EP2)" and "ANM wave V" in prov["notes"]
    ref = records[1].recording
    assert ref.key == "sub-05_task-MusicvsSpeech_eeg.vhdr" and ref.run == 1 and ref.duration == 12.0
    assert ref.onset == pytest.approx((SHAN_TRIALS[2][0] + TUBE_DELAY * FS) / FS)
    whole = ref.data_fn()
    assert json.loads(whole.info["description"]) == {"positions": prov["positions"]}
    assert all(np.any(whole.info["chs"][i]["loc"][:3]) for i in range(len(SCALP)))


def test_shan2024_continuous_layout(shan, tmp_path):
    records = list(Shan2024Adaptor(str(shan[0] / "dl")).parse())
    sliced = _continuous(tmp_path, records)
    _check_slices(records, sliced)
    trial = sliced[5, 1].neural_data_fn()
    assert json.loads(trial.info["description"])["positions"].startswith("template (MNE standard_1020")
    assert all(np.any(trial.info["chs"][i]["loc"][:3]) for i in range(len(SCALP)))
    ep1 = trial.info["chs"][trial.ch_names.index("EP1")]["loc"][:3]
    assert not (np.isfinite(ep1).all() and np.any(ep1))  # no position
