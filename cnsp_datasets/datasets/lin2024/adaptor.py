from __future__ import annotations

import os
from typing import Callable, Iterable

import mne
import pandas as pd
from mne.io import BaseRaw

from cnsp_datasets.datasets.lin2024.alignment.isc_offsets import CSV as ISC_OFFSETS
from cnsp_datasets.standardise.adaptor import BaseAdaptor
from cnsp_datasets.standardise.iohelpers import mark_bads, template_montage, unique_index
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import TrialRecord

SUBJECTS = [f"S{s:03d}" for s in range(1, 21)]
N_TRIALS = 20
# Paper Table 1 = the authors' main.py labels (same list for every subject): attended side per trial position;
# the talkers sit at -/+ AZIMUTH[(k - 1) // 4] deg.
ATTEND_LEFT = [1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1]
AZIMUTH = [90, 60, 45, 30, 5]
BADS = {"S002": ["CPz", "TP9"], "S016": ["TP9"]}  # 1-40 Hz SD > 5x the median in 6-20 of 20 trials (notes.md 5)
JITTER_MS = 11  # SD of (E - S) duration residuals across subjects (16 ms, 20 ms steps) / sqrt(2) (notes.md 6)
STIMULUS_UNAVAILABLE = ("not shared: 40 HSK Chinese stories (two talkers, HRTF-filtered, 44.1 kHz); the release has "
                        "no audio, envelope or transcript")
REFERENCE = "common online reference, not in the data (probably FCz: in the authors' 64-channel list)"
NOTES = ("Trial = presentation position k, cut by the authors (eutils/crop.py) from the trail<k>S to the trail<k>E "
         "software marker (Python playback script, BrainVision markers on 20 ms blocks) after a 1 Hz high-pass of "
         "the whole recording; the sample at E is dropped. Not raw: info['highpass'] 1 Hz. Sound latency after the "
         "S marker unknown and not corrected (li2022, same lab and marker scheme: +0.216 s, brain-based); a latency "
         "shared by all subjects is likely. Subjects are mutually aligned: inter-subject offsets SD 6.6 ms "
         "(etard2019, hardware-timed: 5.3 ms), S014 +20 ms, S002 no shared response (inter_subject_offset_ms, "
         "alignment/isc_offsets.csv; not applied). Drift not estimable. No stimulus: see stimulus_unavailable; "
         "validation_tier null = untestable.")


class Lin2024Adaptor(BaseAdaptor):
    """
    Lin et al. 2024 ASA (Zenodo 11541114): 20 listeners x 20 trials (~57-93 s) attending one of two Mandarin
    stories, HRTF-spatialised to +-90/60/45/30/5 deg; BrainAmp 63 EEG + ECG at 500 Hz, 1 Hz high-passed and cut
    per trial by the authors. The audio is not shared, so trials have no stimulus. Reads the unzipped release:
    `S0NN/E1/S0NN_E1_Trial<k>_raw.fif`. See notes.md.
    """

    def __init__(self, download_dir: str):
        super().__init__(download_dir)
        files = unique_index(self.sorted_glob(download_dir, "S*/E1/S*_E1_Trial*_raw.fif"))
        expected = {f"{s}_E1_Trial{k}_raw.fif" for s in SUBJECTS for k in range(1, N_TRIALS + 1)}
        self.require(set(files) == expected, f"{download_dir!r}: expected S001..S020/E1/S0NN_E1_Trial1..20_raw.fif "
                     f"(unzip S0NN.zip there); missing {sorted(expected - set(files))[:5]}, "
                     f"unexpected {sorted(set(files) - expected)[:5]}")
        wrong = [p for name, p in files.items() if p.split(os.sep)[-3] != name[:4]]
        self.require(not wrong, f"files in another subject's folder: {wrong[:5]}")
        self.files = files
        self.isc = pd.read_csv(ISC_OFFSETS).set_index("participant")

    def parse(self) -> Iterable[TrialRecord]:
        for sub in SUBJECTS:
            isc = self.isc.loc[sub]
            for k in range(1, N_TRIALS + 1):
                name = f"{sub}_E1_Trial{k}_raw.fif"
                side = "left" if ATTEND_LEFT[k - 1] else "right"
                azimuth = AZIMUTH[(k - 1) // 4] * (-1 if side == "left" else 1)
                fields = dict(
                    participant=sub, trial_file=name,
                    inter_subject_offset_ms=None if pd.isna(isc.offset_ms) else float(isc.offset_ms),
                    shared_response=bool(isc.shared_response), stimulus_unavailable=STIMULUS_UNAVAILABLE,
                    attend_side_source="paper Table 1 = authors' main.py labels (same for all subjects)",
                    reference=REFERENCE, units_as_shipped="V (fif)",
                    preprocessing_as_shipped="1 Hz high-pass (MNE FIR, authors' eutils/crop.py)",
                )
                yield TrialRecord(
                    subject=int(sub[1:]), session=1, trial=k, condition=f"attend{azimuth:+d}", ns_type="eeg",
                    stimulus=[], neural_data_fn=_eeg_loader(self.files[name], k, BADS.get(sub, []), fields),
                    factors=dict(attend_side=side, attend_azimuth_deg=float(azimuth), n_talkers=2,
                                 spatialisation="hrtf"),
                )


def _eeg_loader(path: str, k: int, bads: list[str], fields: dict) -> Callable[[], BaseRaw]:
    """The authors' trial cut without the sample at the E marker; ECG typed ecg, template positions."""
    def _loader() -> BaseRaw:
        raw = mne.io.read_raw_fif(path, preload=False, verbose="ERROR")
        _check_markers(raw, k, path)
        raw.crop(0, raw.times[-1], include_tmax=False).load_data(verbose="ERROR")
        raw.set_annotations(None)  # the S/E markers are the trial bounds
        raw.set_channel_types({"ECG": "ecg"})
        positions = template_montage(raw, "standard_1020")
        mark_bads(raw, bads)
        raw.info["description"] = provenance(
            "sw_trigger", "software (paper: Python-scripted playback and EEG marking; trail<k>S/E markers)", NOTES,
            drift_ppm=None, jitter_ms=JITTER_MS, validation_tier=None, **fields, positions=positions)
        return raw
    return _loader


def _check_markers(raw: BaseRaw, k: int, path: str) -> None:
    """The file's annotations are exactly trail<k>S at its first sample and trail<k>E at its last (+-1 sample)."""
    ann = raw.annotations
    expected = [f"STIM/trail{k}S", f"STIM/trail{k}E"]
    if sorted(ann.description) != sorted(expected):
        raise ValueError(f"{path}: annotations {list(ann.description)}, expected {expected}")
    samples = {d: o * raw.info["sfreq"] - raw.first_samp for d, o in zip(ann.description, ann.onset)}
    if abs(samples[expected[0]]) > 1 or abs(samples[expected[1]] - (raw.n_times - 1)) > 1:
        raise ValueError(f"{path}: markers at samples {samples}, expected 0 and {raw.n_times - 1}")


ADAPTOR = Lin2024Adaptor
