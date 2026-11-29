from __future__ import annotations

import math
import os
import re
from functools import lru_cache
from typing import Callable, Iterable

import mne
import numpy as np
import pandas as pd
import soundfile as sf

from cnsp_datasets.standardise.adaptor import BaseAdaptor
from cnsp_datasets.standardise.clock import resample_on_audio_clock
from cnsp_datasets.standardise.iohelpers import audio_loader, mark_bads, status_edges, template_montage
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

EEG_FS = 1000
FS_AUDIO = 48000
N_TRIALS = 20
SUBJECTS = range(1, 19)
# Curry 8 labels as shipped: 64 cap channels (M1/M2 mastoids, CB1/CB2 inferior occipital), then the others
LABELS = ("FP1 FPZ FP2 AF3 AF4 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8 T7 C5 C3 C1 CZ C2 C4 C6 "
          "T8 M1 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 M2 P7 P5 P3 P1 PZ P2 P4 P6 P8 PO7 PO5 PO3 POZ PO4 PO6 PO8 CB1 O1 "
          "OZ O2 CB2 HEO VEO EKG EMG Trigger").split()
OTHERS = {"HEO": ("HEOG", "eog"), "VEO": ("VEOG", "eog"), "EKG": ("EKG", "ecg"), "EMG": ("EMG", "emg"),
          "M1": ("M1", "misc"), "M2": ("M2", "misc")}
# .dpa keys checked against these values (every occurrence; DataUnit is given for both channel groups)
HEADER = {"DataByteOrder": "INTEL", "DataSampOrder": "SAMP", "NumChannels": "69", "SampleFreqHz": "1000",
          "DataUnit": "uV", "CommonScale": "1", "CommonOffset": "0"}
# trials the authors drop: each repeats an earlier subject's (left, right) wav pair (notes.md section 3)
AUTHORS_EXCLUDED = {(13, 16): (2, 16), (14, 13): (3, 13), (16, 4): (6, 4), (17, 18): (7, 18)}
# near-flat channels next to the reference: 1-9 Hz SD over the 20 trials < 0.2 x the subject's median (notes.md,
# "Adaptor"); CPz in every subject but s3, Cz in five, the disconnected EMG of s12
BADS = {s: ["CPz"] for s in SUBJECTS if s != 3} | {2: ["CPz", "Cz"], 8: ["CPz", "Cz"], 9: ["CPz", "Cz"],
                                                   11: ["CPz", "Cz"], 12: ["CPz", "EMG"], 14: ["CPz", "Cz"]}
SIDES = {"L": "left", "R": "right"}
REFERENCE = ("next to CPz (inferred: smallest amplitudes at CPz/Cz/CP2 in every subject, CPz near-flat in all but "
             "s3; not recorded in the header)")
NOTES = ("Trial k = EEG [trigger k, trigger k + 120 s): rising edge of code k on the Trigger channel (0xFF00 + k, "
         "~8 ms pulse, 1 ms resolution). The trigger's sender and the trigger-to-sound latency are undocumented; no "
         "audio copy, so onset and drift are not measurable from hardware (decoder audio-shift check: 0 +- 50 ms "
         "in 3 subjects, notes.md section 7). Not corrected. Raw DC-coupled EEG (uV as shipped, per-channel offsets of "
         "mV): high-pass before use. The wavs keep their 0-0.37 s leading silence. The attended side alternates with "
         "the trial (odd = left), so side, talker and trial parity are confounded within a subject.")
S1_NOTE = ("s1.cdt lacks the first 1,408,800 samples of the recording (an aborted first attempt): its .dpa "
           "NumSamples and .ceo positions are stale; triggers are read from the Trigger channel")


class Xu2026Adaptor(BaseAdaptor):
    """
    Xu et al. 2026 USTC brain-assisted speech enhancement dataset (Zenodo 18366436): 18 listeners (s1-s18), 20 trials
    of 120 s, dichotic Mandarin news (one talker per ear, a fixed talker pair per subject), attend one ear.
    Neuroscan SynAmps, Curry 8 .cdt (64 cap channels + HEO/VEO/EKG/EMG + Trigger) at 1000 Hz, one continuous
    recording per subject, read with an own memmap reader (s1's header is stale).

    Trial k (the trial table row, also the trigger code) = EEG from trigger k for the 120 s of the wavs; stimuli
    the left and right clean wavs, attended side from group1.xlsx. The authors' four excluded trials (duplicate
    wav pairs) are kept and flagged (factor authors_excluded). No options. See notes.md.
    """

    def __init__(self, download_dir: str):
        super().__init__(download_dir)
        table = pd.read_excel(self.path("group1.xlsx"), sheet_name="Sheet1", dtype=str)
        table["Subject"] = table["Subject"].ffill()
        self.trials, seen = {}, {}
        for i, row in enumerate(table.itertuples()):
            m = re.fullmatch(r"\s*(\d+)、\s*([fm]\d)_([fm]\d)_(\d+)_(\d+)\.wav\s*", row.Trial)
            subject, trial = int(row.Subject[1:]), i % N_TRIALS + 1
            if m is None or int(m[1]) != trial or row.attended not in SIDES or (subject, trial) in self.trials:
                raise ValueError(f"group1.xlsx row {i + 2}: unexpected entry {row.Trial!r} / {row.attended!r}")
            pair = (f"{m[2]}_{m[4]}", f"{m[3]}_{m[5]}")
            self.trials[subject, trial] = pair, row.attended, seen.get(pair)
            seen.setdefault(pair, (subject, trial))
        duplicates = {k: v[2] for k, v in self.trials.items() if v[2]}
        if duplicates != AUTHORS_EXCLUDED:
            raise ValueError(f"duplicate wav pairs {duplicates} differ from the authors' exclusions")
        self.cdt = {s: self.path("EEG", f"s{s}.cdt") for s in sorted({s for s, _ in self.trials})}
        self.wav = {n: self.path("Audio", f"{n}.wav") for pair, _, _ in self.trials.values() for n in pair}
        self.frames = {n: sf.info(p).frames for n, p in self.wav.items()}

    def parse(self) -> Iterable[TrialRecord]:
        for (subject, trial), (pair, side, duplicate) in self.trials.items():
            attended = pair[0] if side == "L" else pair[1]
            stimuli = [StimulusRecord("audio", n, audio_loader(self.wav[n], expect_fs=FS_AUDIO, expect_channels=1),
                                      is_attended=n == attended) for n in pair]
            n_out = math.ceil(max(self.frames[n] for n in pair) * EEG_FS / FS_AUDIO)
            meta = dict(participant=f"s{subject}", left_wav=pair[0], right_wav=pair[1], attended_side=SIDES[side],
                        attended_talker=attended.split("_")[0], authors_excluded=duplicate is not None,
                        duplicate_pair_of=None if duplicate is None else f"s{duplicate[0]} trial {duplicate[1]}")
            yield TrialRecord(
                subject=subject, session=1, trial=trial, condition=f"competing-f{side}-dichotic", ns_type="eeg",
                stimulus=stimuli, task="competing_speakers",
                factors=dict(attend_side=SIDES[side], attend_talker=meta["attended_talker"], n_talkers=2,
                             spatialisation="dichotic", authors_excluded=meta["authors_excluded"]),
                neural_data_fn=_eeg_loader(self.cdt[subject], trial, n_out, BADS.get(subject, []), meta))


@lru_cache(maxsize=1)
def _recording(cdt: str) -> tuple[np.memmap, dict, str]:
    """Memmap (samples x 69, uV), {trigger code: rising-edge sample}, recording date; header checked."""
    with open(cdt + ".dpa", encoding="utf-8-sig", errors="replace") as f:
        text = f.read()
    for key, value in HEADER.items():
        found = re.findall(rf"^\s*{key}\s*=\s*(\S*)\s*$", text, re.M)
        if not found or set(found) != {value}:
            raise ValueError(f"{cdt}.dpa: {key} = {found}, expected {value}")
    labels = [ln.strip() for block in ("LABELS", "LABELS_OTHERS")
              for ln in re.search(rf"^{block} START_LIST[^\n]*\n(.*?)^{block} END_LIST", text, re.M | re.S)[1]
              .splitlines() if ln.strip()]
    if labels != LABELS:
        raise ValueError(f"{cdt}.dpa: channel labels differ from the expected {len(LABELS)}")
    date = "{:04d}-{:02d}-{:02d}".format(*(int(re.search(rf"Start{k}\s*=\s*(\d+)", text)[1])
                                           for k in ("Year", "Month", "Day")))
    size = os.path.getsize(cdt)
    if size % (4 * len(LABELS)):
        raise ValueError(f"{cdt}: {size} bytes is not a whole number of {len(LABELS)}-channel float32 samples")
    mm = np.memmap(cdt, dtype="<f4", mode="r", shape=(size // (4 * len(LABELS)), len(LABELS)))
    trigger = np.asarray(mm[:, -1])
    edges = status_edges(trigger, mask=0xFF)
    codes = (np.rint(trigger[edges]).astype(np.int64) & 0xFF).tolist()
    if codes != list(range(1, N_TRIALS + 1)) or np.any(np.rint(trigger[edges]) - codes != 0xFF00):
        raise ValueError(f"{cdt}: trigger codes {codes}, expected 0xFF00 + 1..{N_TRIALS} once each, in order")
    return mm, dict(zip(codes, edges.tolist())), date


def _info() -> mne.Info:
    """Channel names (10-10 case, HEOG/VEOG) and types of the 68 data columns."""
    case = {c.upper(): c for c in mne.channels.make_standard_montage("standard_1005").ch_names}
    names, types = [], []
    for label in LABELS[:-1]:
        name, kind = OTHERS.get(label, (case.get(label, label), "eeg"))
        names.append(name)
        types.append(kind)
    return mne.create_info(names, EEG_FS, types)


def _eeg_loader(cdt: str, trial: int, n_out: int, bads: list, meta: dict) -> Callable[[], mne.io.BaseRaw]:
    """The 68 data channels from trigger `trial` for n_out samples, uV -> V, template positions."""
    def _loader() -> mne.io.BaseRaw:
        mm, onsets, date = _recording(cdt)
        onset = onsets[trial]
        data = resample_on_audio_clock(lambda a, b: np.asarray(mm[a:b, :-1], dtype=np.float64).T * 1e-6,
                                       len(mm), EEG_FS, onset, n_out, strict=True, label=cdt)
        raw = mne.io.RawArray(data, _info(), verbose="ERROR")
        positions = template_montage(raw, "standard_1005")
        mark_bads(raw, bads)
        raw.info["description"] = provenance(
            "onset_only", "unknown (pulse on the amplifier Trigger channel, 1 ms resolution; its sender and the "
            "trigger-to-sound latency are undocumented)", NOTES, drift_ppm=None, jitter_ms=None,
            validation_tier=None, **meta, trigger_code=trial, trigger_sample=onset, recording_date=date,
            file_note=S1_NOTE if os.path.basename(cdt) == "s1.cdt" else None, reference=REFERENCE,
            units_as_shipped="uV (Curry 8 float32, DataUnit = uV)", positions=positions,
            amplifier="Neuroscan SynAmps (Curry 8), Quik-Cap 64; online low-pass order-2 Butterworth (cut-off "
                      "undocumented), DC-coupled",
            external_sensors={"M1": "left mastoid", "M2": "right mastoid"},
            bads_source="near-flat channels (1-9 Hz SD < 0.2 x the subject's median; next to the reference)")
        return raw
    return _loader


ADAPTOR = Xu2026Adaptor
