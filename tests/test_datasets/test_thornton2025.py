"""thornton2025: template in-ear positions, factors and ns_type (2026-11-28), on a toy release."""
import json

import h5py
import numpy as np
import pandas as pd
import soundfile

from cnsp_datasets import reader
from cnsp_datasets.datasets.thornton2025 import adaptor as a
from cnsp_datasets.standardise.default_sink import DefaultSink


def _release(root):
    up = root / a.ROOT
    (up / "audio").mkdir(parents=True)
    with h5py.File(up / "eeg_data.h5", "w") as f:
        f["channels"] = np.array([b"left_ear", b"right_ear"])
        for t in (1, 5):
            f[f"eeg/sub-000/trial_{t:02d}"] = np.random.default_rng(t).standard_normal((2, 512))
        f["eeg/sub-001/trial_01"] = np.zeros((2, 0))  # empty trial: skipped
        for t in (1, 5):
            for role in ("attended", "ignored"):
                soundfile.write(up / "audio" / f"trial_{t:02d}_{role}.wav", np.zeros(8000, np.float32), 4000,
                                subtype="FLOAT")


def test_template_positions():
    p = a.template_positions()
    mm = {k: np.round(v * 1e3, 1) for k, v in p.items()}
    assert np.allclose(mm["lpa"], [-82.5, 0, 0], atol=0.1) and np.allclose(mm["rpa"], [82.5, 0, 0], atol=0.1)
    assert np.allclose(mm["left_ear"], [-74.5, -10, -5], atol=0.1)
    assert np.allclose(mm["right_ear"], [74.5, -10, -5], atol=0.1)
    assert np.allclose(mm["FT7"], [-82.5, 44.8, 27.7], atol=0.1)


def test_parse_factors_montage_and_sink(tmp_path):
    _release(tmp_path / "dl")
    records = list(a.Thornton2025Adaptor(str(tmp_path / "dl")).parse())
    assert [(r.subject, r.trial) for r in records] == [(0, 1), (0, 5)]
    assert {r.ns_type for r in records} == {"in-ear-eeg"}
    assert [r.factors["attend_talker"] for r in records] == ["male", "female"]
    assert [r.factors["story"] for r in records] == [1, 2]
    raw = records[0].neural_data
    assert np.allclose(raw.info["chs"][0]["loc"][:3], a.template_positions()["left_ear"])
    assert np.allclose(raw.info["chs"][1]["loc"][3:6], a.template_positions()["FT7"])  # reference position
    prov = json.loads(raw.info["description"])
    assert prov["positions"].startswith("template") and "story" not in prov and "attended_talker" not in prov

    sink = DefaultSink(tmp_path / "std", dataset_name="thornton2025", default_task="competing_speakers")
    for r in records:
        sink.save_record(r)
    eeg = tmp_path / "std/sub-000/ses-001/eeg"
    assert sorted(p.name for p in eeg.glob("*.vhdr")) == [
        "sub-000_ses-001_task-competingSpeakers_acq-inEar_run-001_eeg.vhdr",
        "sub-000_ses-001_task-competingSpeakers_acq-inEar_run-005_eeg.vhdr"]
    tsv = pd.read_csv(eeg / "sub-000_ses-001_acq-inEar_electrodes.tsv", sep="\t")
    assert tsv.name.tolist() == ["left_ear", "right_ear", "FT7"]
    coords = json.loads((eeg / "sub-000_ses-001_acq-inEar_coordsystem.json").read_text())
    assert coords["CnspPositionSource"] == "template"
    df = reader.read_dataset(tmp_path / "std")
    assert df["condition", "attend_talker"].tolist() == ["male", "female"]
    assert df["condition", "story"].tolist() == [1, 2]
    back = reader.load_neural(df["trial", "neural_path"].iloc[0])
    assert np.allclose(back.info["chs"][1]["loc"][:3], a.template_positions()["right_ear"], atol=1e-6)
