from __future__ import annotations

import os
import re
from typing import Callable, Iterator

import mne
import pandas as pd
import soundfile
import textgrid as tglib

from cnsp_datasets.standardise.adaptor import BaseAdaptor
from cnsp_datasets.standardise.clock import crop_on_audio_clock
from cnsp_datasets.standardise.iohelpers import audio_loader, mark_bads, textgrid
from cnsp_datasets.standardise.provenance import provenance
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

UNIT_SCALE = 1e-6  # the files hold microvolts labelled as volts (pybv export of µV data; notes.md "Units")
NOTES = ("OpenNeuro ds004408: one recording per audio segment, its first sample at the segment's onset (README; "
         "how the onset was found is not documented). EEG cut to the audio duration from sample 0; no drift "
         "correction. Shipped values were microvolts labelled as volts; scaled to volts.")


class Broderick2019NaturalOpenneuroAdaptor(BaseAdaptor):
    """
    Di Liberto et al. (2015) / Broderick et al. (2018) natural speech ("The Old Man and the Sea"), OpenNeuro
    ds004408 v1.0.8: the same experiment as broderick2019_natural (Dryad), at 512 Hz with the audio.

    Layout: sub-XXX/eeg/sub-XXX_task-listening_run-NN_eeg.vhdr (BrainVision float32, 128 BioSemi channels A1..D32,
    512 Hz, unfiltered, unreferenced, no markers), *_channels.tsv (bad channels per run), stimuli/audioNN.wav
    (44.1 kHz stereo) and audioNN.TextGrid (words and phones, Prosodylab-Aligner). Run NN played audioNN.

    One trial per subject x run: the recording from sample 0 for the duration of the audio (the recordings run
    1.4-300 s past its end), native 512 Hz, original (no) reference, biosemi128 positions, the run's bads from
    channels.tsv. Subjects as integers, written as the shipped labels sub-001..019 (not the Dryad SubjectN numbers,
    notes.md).
    Stimuli: the wav as shipped (both channels) and a TextGrid (tiers words, phones; labels and times as shipped).

    subjects: only these subjects (e.g. [1, 2] or ["001", "002"]); None: all.
    """

    def __init__(self, download_dir: str, subjects: list | None = None):
        super().__init__(download_dir)
        self.path("stimuli")
        self.subjects = None if subjects is None else {int(s) for s in subjects}

    def parse(self) -> Iterator[TrialRecord]:
        for vhdr in self.sorted_glob(self.download_dir, "sub-*/eeg/sub-*_task-listening_run-*_eeg.vhdr"):
            match = re.fullmatch(r"sub-(\d+)_task-listening_run-(\d+)_eeg\.vhdr", os.path.basename(vhdr))
            self.require(match is not None, f"{vhdr}: unexpected file name")
            subject, run = int(match[1]), int(match[2])
            if self.subjects is not None and subject not in self.subjects:
                continue
            name = f"audio{run:02d}"
            wav = self.path("stimuli", f"{name}.wav")
            stimuli = [
                StimulusRecord("audio", name, audio_loader(wav), True, feature_name="audio"),
                StimulusRecord("audio", name, _textgrid_loader(self.path("stimuli", f"{name}.TextGrid"), wav), True,
                               feature_name="textgrid"),
            ]
            yield TrialRecord(subject=subject, session=1, trial=run, condition="natural", ns_type="eeg",
                              stimulus=stimuli, neural_data_fn=_eeg_loader(vhdr, wav, run))


def _eeg_loader(vhdr: str, wav: str, run: int) -> Callable[[], mne.io.BaseRaw]:
    """The recording cut to the audio from sample 0, scaled to volts, biosemi128 positions, bads from channels.tsv."""
    def _loader() -> mne.io.BaseRaw:
        raw = mne.io.read_raw_brainvision(vhdr, preload=False, verbose="ERROR")
        raw = crop_on_audio_clock(raw, 0, round(_duration(wav) * raw.info["sfreq"]))
        raw.apply_function(lambda x: x * UNIT_SCALE, channel_wise=False)
        raw.set_montage("biosemi128")
        channels = pd.read_csv(vhdr.replace("_eeg.vhdr", "_channels.tsv"), sep="\t")
        mark_bads(raw, channels.name[channels.status == "bad"])
        raw.info["description"] = provenance("onset_only", "unknown (README: starts aligned; method undocumented)",
                                             NOTES, run=run, audio=os.path.basename(wav))
        return raw
    return _loader


def _textgrid_loader(path: str, wav: str) -> Callable[[], str]:
    """The shipped TextGrid rewritten (words first, then phones; xmax at least the audio's end)."""
    def _loader() -> str:
        tg = tglib.TextGrid()
        tg.read(path, round_digits=6)
        tiers = {name: [(i.minTime, i.maxTime, i.mark) for i in tg.getFirst(name) if i.mark]
                 for name in ("words", "phones")}
        return textgrid(tiers, xmax=max(tg.maxTime, _duration(wav)), on_overlap="raise")
    return _loader


def _duration(wav: str) -> float:
    """Duration of a wav (s), from its header."""
    info = soundfile.info(wav)
    return info.frames / info.samplerate


ADAPTOR = Broderick2019NaturalOpenneuroAdaptor
