"""broderick2019_natural_openneuro (OpenNeuro ds004408) on a synthetic download."""
import json

import numpy as np
import pandas as pd
import soundfile
from pybv import write_brainvision

from cnsp_datasets.datasets.broderick2019_natural.cnd import CHANNELS
from cnsp_datasets.datasets.broderick2019_natural_openneuro import adaptor

TG = """File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0.0
xmax = 1.9
tiers? <exists>
size = 2
item []:
\titem [1]:
\t\tclass = "IntervalTier"
\t\tname = "phones"
\t\txmin = 0.0
\t\txmax = 1.9
\t\tintervals: size = 3
\t\t\tintervals [1]:
\t\t\t\txmin = 0.0
\t\t\t\txmax = 0.5
\t\t\t\ttext = "sil"
\t\t\tintervals [2]:
\t\t\t\txmin = 0.5
\t\t\t\txmax = 0.8
\t\t\t\ttext = "HH"
\t\t\tintervals [3]:
\t\t\t\txmin = 0.8
\t\t\t\txmax = 1.9
\t\t\t\ttext = ""
\titem [2]:
\t\tclass = "IntervalTier"
\t\tname = "words"
\t\txmin = 0.0
\t\txmax = 1.9
\t\tintervals: size = 2
\t\t\tintervals [1]:
\t\t\t\txmin = 0.0
\t\t\t\txmax = 0.5
\t\t\t\ttext = "sp"
\t\t\tintervals [2]:
\t\t\t\txmin = 0.5
\t\t\t\txmax = 1.9
\t\t\t\ttext = "HE"
"""


def test_parse_and_load(tmp_path):
    eeg_dir, stim = tmp_path / "sub-003" / "eeg", tmp_path / "stimuli"
    eeg_dir.mkdir(parents=True)
    stim.mkdir()
    fs_audio, n_eeg = 8000, 3 * 512
    soundfile.write(stim / "audio02.wav", np.zeros((2 * fs_audio, 2), np.float32), fs_audio)  # 2 s, stereo
    (stim / "audio02.TextGrid").write_text(TG)
    x = np.random.default_rng(0).standard_normal((128, n_eeg)) * 10  # "volts" that are really microvolts
    base = "sub-003_task-listening_run-02"
    write_brainvision(data=x, sfreq=512, ch_names=CHANNELS, fname_base=f"{base}_eeg", folder_out=eeg_dir,
                      overwrite=True)
    pd.DataFrame({"name": CHANNELS, "type": "EEG", "status": ["bad" if c == "B7" else "good" for c in CHANNELS]}
                 ).to_csv(eeg_dir / f"{base}_channels.tsv", sep="\t", index=False)

    (trial,) = adaptor.ADAPTOR(str(tmp_path)).parse()
    assert (trial.subject, trial.trial, trial.condition) == (3, 2, "natural")
    assert [(s.name, s.feature_name) for s in trial.stimulus] == [("audio02", "audio"), ("audio02", "textgrid")]
    raw = trial.neural_data
    assert raw.n_times == 1024 and raw.info["sfreq"] == 512 and raw.info["bads"] == ["B7"]
    np.testing.assert_allclose(raw.get_data(), 1e-6 * x[:, :1024], rtol=1e-6)
    assert raw.get_montage() is not None and set(raw.get_channel_types()) == {"eeg"}
    prov = json.loads(raw.info["description"])
    assert (prov["alignment_method"], prov["run"], prov["audio"]) == ("onset_only", 2, "audio02.wav")
    audio = trial.stimulus[0].stim_data
    assert audio["fs"] == fs_audio and audio["data"].shape == (2, 2 * fs_audio)
    tg = trial.stimulus[1].stim_data
    assert tg.index('name = "words"') < tg.index('name = "phones"') and "xmax = 2.0" in tg
    assert '"HE"' in tg and '"sil"' in tg
    assert list(adaptor.ADAPTOR(str(tmp_path), subjects=[1]).parse()) == []
