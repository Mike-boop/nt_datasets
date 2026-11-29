from __future__ import annotations

import os
import re
from typing import Callable, Iterable

import mne
from mne.io import BaseRaw

from cnsp_datasets.standardise.adaptor import BaseAdaptor
from cnsp_datasets.standardise.iohelpers import mark_bads
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import TrialRecord

N_SUBJECTS, N_TRIALS = 20, 20
# Paper Table 1 = the authors' main.py labels (same list for every subject): attended side per trial position;
# the talkers sit at -/+ AZIMUTH[(k - 1) // 4] deg.
ATTEND_LEFT = [1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1]
AZIMUTH = [90, 60, 45, 30, 5]
BADS = {2: ["CPz", "TP9"], 16: ["TP9"]}  # 1-40 Hz SD > 5x the subject median in 6-20 of 20 trials (notes.md 5)
# Inter-subject offsets (ms, > 0 = later than the group; leave-one-out CorrCA, 1-8 Hz; investigation/report.md).
# Not applied. S002 has no shared response with the group (None).
ISC_OFFSET_MS = {1: -4.9, 2: None, 3: 5.8, 4: -1.5, 5: -5.5, 6: 1.4, 7: 2.2, 8: 9.2, 9: 1.4, 10: -3.4, 11: 9.0,
                 12: 8.4, 13: -1.1, 14: 19.9, 15: 0.9, 16: -2.6, 17: 7.8, 18: -0.9, 19: -3.1, 20: -6.0}
JITTER_MS = 11  # SD of (E - S) duration residuals across subjects (16 ms, 20 ms steps) / sqrt(2) (notes.md 6)
STIMULUS_UNAVAILABLE = ("not shared: 40 HSK Chinese stories (two talkers, HRTF-filtered, 44.1 kHz); the release has "
                        "no audio, envelope or transcript")
REFERENCE = "common online reference electrode not in the data (probably FCz, the one 10-10 site of the cap missing)"
NOTES = ("Trial = presentation position k, cut by the authors (eutils/crop.py) from the trail<k>S to the trail<k>E "
         "software marker (Python playback script, BrainVision markers on 20 ms blocks) after a 1 Hz high-pass of "
         "the whole recording; the sample at E is dropped. Not raw: info['highpass'] 1 Hz. Sound latency after the "
         "S marker unknown and not corrected (li2022, same lab and marker scheme: +0.216 s, brain-based); a latency "
         "shared by all subjects is likely. Subjects are mutually aligned: inter-subject offsets SD 6.6 ms "
         "(etard2019, hardware-timed: 5.3 ms), S014 +20 ms, S002 no shared response (inter_subject_offset_ms; "
         "not applied). Drift not estimable. No stimulus: see stimulus_unavailable; validation_tier null = "
         "untestable.")


class Lin2024Adaptor(BaseAdaptor):
    """
    Lin et al. 2024 ASA (Zenodo 11541114): 20 listeners x 20 trials (~57-93 s) attending one of two Mandarin
    stories, HRTF-spatialised to +-90/60/45/30/5 deg; BrainAmp 63 EEG + ECG at 500 Hz, 1 Hz high-passed and cut
    per trial by the authors. The audio is not shared, so trials have no stimulus. Reads the unzipped release:
    `S0NN/E1/S0NN_E1_Trial<k>_raw.fif`. See notes.md.
    """

    def __init__(self, download_dir: str):
        super().__init__(download_dir)
        self.files = {}
        for path in self.sorted_glob(download_dir, "S[0-9][0-9][0-9]/E1/S*_E1_Trial*_raw.fif"):
            m = re.fullmatch(r"S(\d{3})_E1_Trial(\d+)_raw\.fif", os.path.basename(path))
            self.require(m is not None and path.split(os.sep)[-3] == f"S{m[1]}", f"unexpected file {path}")
            self.files.setdefault(int(m[1]), {})[int(m[2])] = path
        self.require(sorted(self.files) == list(range(1, N_SUBJECTS + 1)),
                     f"expected S001..S{N_SUBJECTS:03d}/E1 under {download_dir!r} (unzip S0NN.zip there), "
                     f"found {sorted(self.files)}")
        for sub, trials in self.files.items():
            self.require(sorted(trials) == list(range(1, N_TRIALS + 1)), f"S{sub:03d}: trials {sorted(trials)}")

    def parse(self) -> Iterable[TrialRecord]:
        for sub, trials in sorted(self.files.items()):
            for k in range(1, N_TRIALS + 1):
                side = "left" if ATTEND_LEFT[k - 1] else "right"
                azimuth = AZIMUTH[(k - 1) // 4] * (-1 if side == "left" else 1)
                description = provenance(
                    "sw_trigger", "software (paper: Python-scripted playback and EEG marking; trail<k>S/E markers)",
                    NOTES, drift_ppm=None, jitter_ms=JITTER_MS, validation_tier=None, participant=f"S{sub:03d}",
                    trial_file=os.path.basename(trials[k]), inter_subject_offset_ms=ISC_OFFSET_MS[sub],
                    shared_response=ISC_OFFSET_MS[sub] is not None, stimulus_unavailable=STIMULUS_UNAVAILABLE,
                    attend_side_source="paper Table 1 = authors' main.py labels (same for all subjects)",
                    reference=REFERENCE, units_as_shipped="V (fif)",
                    preprocessing_as_shipped="1 Hz high-pass (MNE FIR, authors' eutils/crop.py)",
                    positions="template (MNE standard_1020 by channel name)",
                )
                yield TrialRecord(
                    subject=sub, session=1, trial=k, condition=f"attend{azimuth:+d}", ns_type="eeg", stimulus=[],
                    neural_data_fn=_eeg_loader(trials[k], k, BADS.get(sub, []), description),
                    factors=dict(attend_side=side, attend_azimuth_deg=float(azimuth), n_talkers=2,
                                 spatialisation="hrtf"),
                )


def _eeg_loader(path: str, k: int, bads: list[str], description: str) -> Callable[[], BaseRaw]:
    """The authors' trial cut without the sample at the E marker; ECG typed ecg, template positions."""
    def _loader() -> BaseRaw:
        raw = mne.io.read_raw_fif(path, preload=False, verbose="ERROR")
        marks = dict(zip(raw.annotations.description, raw.annotations.onset))
        start = raw.first_samp / raw.info["sfreq"]
        bounds = {f"STIM/trail{k}S": start, f"STIM/trail{k}E": start + raw.times[-1]}
        if set(marks) != set(bounds) or any(abs(marks[d] - t) > 0.002 for d, t in bounds.items()):
            raise ValueError(f"{path}: annotations {list(raw.annotations.description)} do not bound the trial")
        raw.crop(0, raw.times[-1], include_tmax=False).load_data(verbose="ERROR")
        raw.set_annotations(None)  # the S/E markers are the trial bounds
        raw.set_channel_types({"ECG": "ecg"})
        raw.set_montage("standard_1020", verbose="ERROR")
        mark_bads(raw, bads)
        raw.info["description"] = description
        return raw
    return _loader


ADAPTOR = Lin2024Adaptor
