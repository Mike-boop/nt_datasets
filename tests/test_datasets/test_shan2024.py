import json

import mne
import numpy as np

from cnsp_datasets.datasets.shan2024 import adaptor

# channel order of the recordings (authors' derieve_music_speech_cortical.py) + the EP-PreAmp channels
SCALP = ["Fp1", "Fz", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "TP9", "CP5", "CP1", "Pz", "P3", "P7", "O1", "Oz",
         "O2", "P4", "P8", "TP10", "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2", "F4", "F8", "Fp2"]


def test_loader_sets_template_positions(monkeypatch):
    names = SCALP + ["EP1", "EP2"]
    monkeypatch.setattr(adaptor, "load_trial", lambda *a, **k: mne.io.RawArray(
        np.zeros((len(names), 10)), mne.create_info(names, 1000, "eeg"), verbose="ERROR"))
    raw = adaptor.Shan2024Adaptor("/nonexistent")._eeg_loader("x_eeg.vhdr", 0.0, 0.0)()
    assert json.loads(raw.info["description"]) == {"positions": "template (MNE standard_1020; none for EP1, EP2)"}
    assert raw.ch_names == names and set(raw.get_channel_types()) == {"eeg"}
    assert all(np.any(raw.info["chs"][i]["loc"][:3]) for i in range(len(SCALP)))
