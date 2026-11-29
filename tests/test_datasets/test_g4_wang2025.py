"""wang2025: patched BrainVision header outlives the call (synthetic)."""
import os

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
