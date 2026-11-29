"""wang2025: patched BrainVision header, onsets.csv rules, DNN onset table and its application (synthetic)."""
import json
import os

import pytest

from cnsp_datasets.datasets.wang2025.adaptor import patched_header


def test_patched_header(tmp_path):
    vhdr = tmp_path / "sub-26_task-multitalker_eeg.vhdr"
    vhdr.write_text("[Common Infos]\nDataFile=lab_name.eeg\nMarkerFile=lab_name.vmrk\n", encoding="utf-8")
    path = patched_header(str(vhdr))
    assert patched_header(str(vhdr)) == path and os.path.exists(path)
    text = open(path, encoding="utf-8").read()
    stem = str(tmp_path / "sub-26_task-multitalker_eeg")
    assert f"DataFile={stem}.eeg" in text and f"MarkerFile={stem}.vmrk" in text


def _vmrk(tmp_path, markers):
    path = tmp_path / "x.vmrk"
    path.write_text("[Marker Infos]\nMk1=New Segment,,1,1,0,2010\n" + "".join(
        f"Mk{i}=Stimulus,S {c},{p},1,0\n" for i, (c, p) in enumerate(markers, 2)), encoding="utf-8")
    return str(path)


def test_onsets_rules(tmp_path):
    from cnsp_datasets.datasets.wang2025.alignment import onsets as on
    mk = on.markers(_vmrk(tmp_path, [(11, 10001), (11, 20001)]))
    assert mk == {"S11": 20.0}  # first marker, 0-based
    rows = on.subject_rows(1, mk)  # group A, timeline
    assert [(r["onset_s"], r["source"], r["condition"]) for r in rows] == [
        (20.0, "S11", "mixed"), (755.07, "timeline", "mixed"), (1490.14, "timeline", "single_m"),
        (2212.2, "timeline", "single_f")]
    mk = on.markers(_vmrk(tmp_path, [(31, 501), (32, 368001), (33, 735001), (34, 1097001)]))
    rows = on.subject_rows(3, mk, {"sub-03": {"rows": [{"f": 0.01234, "m": -0.0004}, None, None, None]}})  # B
    assert [(r["onset_s"], r["source"], r["condition"]) for r in rows] == [
        (1.0, "S31", "mixed"), (736.0, "S32", "mixed"), (1470.0, "S33", "single_f"), (2197.2, "timeline", "single_m")]
    assert (rows[0]["r_f"], rows[0]["r_m"], rows[1]["r_f"]) == (0.012, -0.0, None)
    assert [r["onset_s"] for r in on.subject_rows(16, {"S11": 0.0})][1:] == [615.06, 1230.12, 1836.2]  # short, B
    rows = on.subject_rows(15, {"S11": 0.0})  # truncated upstream, group unknown
    assert [r["condition"] for r in rows] == ["mixed", "n/a", "n/a", "n/a"] and rows[0]["group"] == "-"


def test_dnn_table_covers_sections():
    import pandas as pd

    from cnsp_datasets.datasets.wang2025.adaptor import DNN_ONSETS, ONSETS
    on = pd.read_csv(ONSETS, keep_default_na=False)
    dnn = pd.read_csv(DNN_ONSETS)
    sections = set(on.loc[on.condition != "n/a", ["sub", "pos"]].itertuples(index=False, name=None))
    assert set(dnn[["sub", "pos"]].itertuples(index=False, name=None)) == sections
    assert (dnn.onset_shift_s == (-dnn.dnn_offset_ms / 1e3).round(4)).all()


def test_dnn_row_sign():
    import numpy as np

    from cnsp_datasets.datasets.wang2025.alignment.dnn_onsets import row

    class Rec:
        subject, trial, condition = 1, 2, "mixed"

    curve = np.zeros(129)  # lags -64..64 at 128 Hz
    curve[64 - 25] = 1.0  # peak at lag -25 samples: the EEG is late
    r = row(Rec, curve, 128.0)
    assert (r["sub"], r["pos"], r["dnn_offset_ms"], r["onset_shift_s"]) == ("sub-01", 2, -195.3, 0.1953)


def test_dnn_onset_applied(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    import soundfile

    from cnsp_datasets.datasets.wang2025 import adaptor as A
    (tmp_path / "stimuli").mkdir()
    for s in ("mix", "single_female", "single_male"):
        soundfile.write(tmp_path / "stimuli" / f"{s}.wav", np.zeros(441), A.AUDIO_FS, subtype="PCM_16")
    pd.DataFrame([dict(participant_id="sub-01", age=26, sex="F", eeg_acq_time="2021-09-10")]).to_csv(
        tmp_path / "participants.tsv", sep="\t", index=False)
    (tmp_path / "sub-01" / "eeg").mkdir(parents=True)
    (tmp_path / "sub-01" / "eeg" / "sub-01_task-multitalker_eeg.vmrk").write_text(
        "Mk2=Stimulus,S 11,21025,1,0\n", encoding="utf-8")  # 42.048 s, as onsets.csv
    calls = []
    monkeypatch.setattr(A, "_eeg_loader", lambda vhdr, onset, *a: calls.append((onset, json.loads(a[-1]))))
    dnn = pd.read_csv(A.DNN_ONSETS).set_index(["sub", "pos"])
    for onset in ("dnn", "none"):
        calls.clear()
        ad = A.Wang2025Adaptor(str(tmp_path), onset=onset)
        ad.onsets = ad.onsets[ad.onsets["sub"] == "sub-01"]
        recs = list(ad.parse())
        assert len(recs) == 4
        for (sample, prov), on in zip(calls, ad.onsets.itertuples()):
            shift = dnn.loc[("sub-01", on.pos), "onset_shift_s"] if onset == "dnn" else 0.0
            assert sample == pytest.approx((on.onset_s + shift) * 500)
            assert prov["onset_correction_s"] == shift and prov["onset_s"] == on.onset_s
            assert prov["alignment_method"] == ("dnn" if onset == "dnn" else
                                                "sw_trigger" if on.pos == 1 else "onset_only")
    with pytest.raises(ValueError):
        A.Wang2025Adaptor(str(tmp_path), onset="shipped")
