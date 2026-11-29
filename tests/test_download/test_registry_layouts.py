"""Registry downloads with `subdir`/`include`/`exclude` put holtze2021 and piazza2025 where their adaptors look."""
import pytest
import numpy as np
import soundfile
from scipy.io import savemat

from cnsp_datasets.datasets.holtze2021 import adaptor as holtze
from cnsp_datasets.datasets.piazza2025_base import adaptor as piazza
from cnsp_datasets.download.download_dataset import Dataset, load_registry

HOLTZE_SCALP = ["participants.tsv", "sourcedata/sub-001_ica_weights_and_badcomps.mat", "sub-001/eeg/x_eeg.set",
                "stimuli/name_quest.mat", "stimuli/sig1_1.mat"]
HOLTZE_AUDIO = [f"stimuli/Block_{b}_32k.wav" for b in range(1, 6)] + ["stimuli/name_time.mat"]
HOLTZE_GRID = ["participants.tsv", "sourcedata/subj_info.mat", "sub-001/eeg/y_eeg.set", "stimuli/beep_time.mat"]
PIAZZA = ["data_CND/ReadMe.txt", "data_CND/L1L/pre_dataSub1.mat", "data_CND/L2L/pre_dataSub1.mat",
          "STIMULI/Audio/HOLE_NDS_p1_16dB.wav", "STIMULI/rising_timesDELTA.xlsx", "R analysis/a.R", ".mat Files/w.mat"]


def _placed(monkeypatch, key, names):
    monkeypatch.setattr(Dataset, "_resolve", lambda self: [{"name": n, "url": "u"} for n in names])
    return [f["name"] for f in load_registry()[key].resolve_downloadables()]


def test_holtze_keys_share_one_download_dir(monkeypatch):
    scalp = [n for n in HOLTZE_SCALP if not n.startswith("sourcedata/")]
    assert _placed(monkeypatch, "holtze2021", HOLTZE_SCALP) == scalp
    assert _placed(monkeypatch, "holtze2021_audio", HOLTZE_AUDIO) == [
        f"stimuli_v1.1.1/stimuli/Block_{b}_32k.wav" for b in range(1, 6)]
    assert _placed(monkeypatch, "holtze2021_ceegrid", HOLTZE_GRID) == ["ds004015/" + n for n in HOLTZE_GRID]


def test_holtze_adaptor_finds_all_sources(monkeypatch, tmp_path):
    for key, names in [("holtze2021", HOLTZE_SCALP), ("holtze2021_audio", HOLTZE_AUDIO),
                       ("holtze2021_ceegrid", HOLTZE_GRID)]:
        for n in _placed(monkeypatch, key, names):
            (tmp_path / n).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / n).touch()
    for b in range(1, 6):
        soundfile.write(tmp_path / holtze.AUDIO_DIR / f"Block_{b}_32k.wav", np.zeros((640, 2), np.int16),
                        holtze.AUDIO_FS, subtype="PCM_16")
    quest = {"name_quest": {"subj": np.array([1.0]), "len": np.array([500.0])}}
    savemat(tmp_path / "stimuli" / "name_quest.mat", quest)
    for s in (1, 2):
        for b in range(1, 6):
            savemat(tmp_path / "stimuli" / f"sig{s}_{b}.mat", {f"sig{s}": np.arange(10.0)[:, None]})
    (tmp_path / "participants.tsv").write_text("participant_id\tattended_ch\n")
    rows = "participant_id\torig_study\nsub-001\tjaeger2020\nsub-002\tjaeger2020\n"
    (tmp_path / "ds004015" / "participants.tsv").write_text(rows)
    savemat(tmp_path / "ds004015" / "sourcedata" / "subj_info.mat", {"subj_info": {"subj_id": ["maj_s07", "maj_s08"]}})
    a = holtze.ADAPTOR(str(tmp_path))
    assert a.grid is not None and a.grid.root == str(tmp_path / "ds004015")
    assert (tmp_path / holtze.AUDIO_DIR / "Block_3_32k.wav").exists()
    assert not (tmp_path / "sourcedata").exists()


@pytest.mark.parametrize("group, other", [("l1l", "L2L"), ("l2l", "L1L")])
def test_piazza_group_keys(monkeypatch, tmp_path, group, other):
    placed = _placed(monkeypatch, f"piazza2025_{group}", PIAZZA)
    assert placed == [f"data_CND/{group.upper()}/pre_dataSub1.mat", "STIMULI/Audio/HOLE_NDS_p1_16dB.wav"]
    root = tmp_path / "data_CND" / group.upper()
    root.mkdir(parents=True)
    savemat(root / piazza.GROUPS[group]["chanlocs"], {"chanlocs": {"labels": ["Cz ", "Afz"]}})
    a = piazza.Piazza2025Adaptor(str(tmp_path), group)
    assert [str(n).strip() for n in a.names] == ["Cz", "AFz"] and a.audio_dir == str(tmp_path / "STIMULI" / "Audio")


def test_whole_piazza_project_unchanged(monkeypatch):
    assert _placed(monkeypatch, "piazza2025", PIAZZA) == PIAZZA


def test_subdir_must_stay_inside():
    for bad in ("../x", "/abs"):
        with pytest.raises(ValueError, match="relative"):
            Dataset("k", "osf", ["i"], "d", subdir=bad)
