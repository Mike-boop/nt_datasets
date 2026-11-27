from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, Iterable

import numpy as np
from mne.io import BaseRaw
from pymatreader import read_mat
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import hilbert, resample_poly

from cnsp_datasets.datasets.broderick2019_natural import cnd
from cnsp_datasets.standardise.adaptor import BaseAdaptor
from cnsp_datasets.standardise.iohelpers import read_wav
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord

log = logging.getLogger(__name__)

MODES = {"natural", "reverse", "both"}
# in an OpenNeuro ds004408 download (registry broderick2019_natural_audio)
WAV = os.path.join("stimuli", "audio{:02d}.wav")
MAX_LAG = 1  # envelope samples (128 Hz) the wav may sit off the shipped envelope
MIN_R = 0.5  # correlation of the wav's envelope with the shipped one


class Broderick2019NaturalAdapter(BaseAdaptor):
    """
    Unified adapter for Broderick 2019 Natural Speech and Reverse variants.

    Layout:
      <root>/
        ├─ Natural Speech/
        │    ├─ EEG/Subject{sub}/Subject{sub}_Run{trial}.mat   (key 'eegData')
        │    └─ Stimuli/Envelopes/audio{trial}_128Hz.mat       (key 'env', fs=128)
        └─ Natural Speech - Reverse/
             ├─ EEG/Subject{sub}/Subject{sub}_Run{trial}.mat   (key 'eegData')
             └─ Stimuli/Envelopes/audio{trial}_128Hz.mat       (key 'env', fs=128)

    mode:
      - "natural": only natural trials (default)
      - "reverse": only reverse trials
      - "both":    iterate over both datasets

    audio_dir: a download of OpenNeuro ds004408 (registry broderick2019_natural_audio; absolute or relative to
    download_dir; default "ds004408"). Trials also get feature "audio": audio{trial}.wav, time-reversed for reverse
    trials, checked on load against the shipped (natural) envelope (ValueError on a mismatch). Verified on the Dryad
    files: the wavs reproduce the shipped envelopes exactly (notes.md); on by default (user, 2026-11-27).
    audio_dir=None leaves the audio out (shipped envelope and words only).

    Reverse trials (the natural stimuli played backwards): with the audio, the envelope and the words are mirrored
    about the wav's duration, so they line up with the reversed wav (the 128 Hz envelope is 1.3-7.7 ms longer than
    the wav; the reversed envelope is resampled onto the mirrored time base). Without it, about the envelope's own
    length, as before.
    """

    def __init__(self, download_dir: str, mode: str = "natural", audio_dir: str | None = "ds004408"):
        super().__init__(download_dir)
        self.mode = self.choice("mode", mode, MODES)
        self.audio_dir = None if audio_dir is None else os.path.join(download_dir, audio_dir)
        if self.audio_dir is not None:
            self.require(os.path.exists(os.path.join(self.audio_dir, WAV.format(1))),
                         f"audio_dir={audio_dir!r}: {WAV.format(1)} not found (download broderick2019_natural_audio)")
        self.trials = list(range(1, 21))

        # small per-mode configuration used by parse()
        self._modes_cfg = []
        if mode in {"natural", "both"}:
            self._modes_cfg.append({
                "mode": "natural",
                "root": os.path.join(download_dir, "Natural Speech"),
                "subjects": list(range(1, 20)),  # 1..19
                "reverse_env": False,
            })
        if mode in {"reverse", "both"}:
            self._modes_cfg.append({
                "mode": "reverse",
                "root": os.path.join(download_dir, "Natural Speech - Reverse"),
                "subjects": list(range(1, 10)),  # 1..9
                "reverse_env": True,
            })

    # --------------------------- Public API ---------------------------

    def parse(self) -> Iterable[TrialRecord]:
        for cfg in self._modes_cfg:
            mode, root, reverse_env = cfg["mode"], cfg["root"], cfg["reverse_env"]
            for sub in cfg["subjects"]:
                for trial in self.trials:
                    eeg_path = os.path.join(root, "EEG", f"Subject{sub}", f"Subject{sub}_Run{trial}.mat")
                    if not os.path.exists(eeg_path):
                        continue

                    stim_base = f"nat-audio-{trial:02d}"
                    stim_name = f"{stim_base}-rev" if mode == "reverse" else stim_base

                    stimuli = [
                        StimulusRecord(
                            modality="audio",
                            name=stim_name,
                            data_fn=self._make_env_loader(trial=trial, reverse=reverse_env),
                            is_attended=True,
                            feature_name="envelope",
                        ),
                        StimulusRecord(
                            modality="audio",
                            name=stim_name,
                            data_fn=self._make_textgrid_loader(run=trial, reverse=reverse_env),
                            is_attended=True,
                            feature_name="textgrid",
                        ),
                    ]
                    if self.audio_dir is not None:
                        stimuli.append(StimulusRecord(
                            modality="audio",
                            name=stim_name,
                            data_fn=self._make_audio_loader(trial=trial, reverse=reverse_env),
                            is_attended=True,
                            feature_name="audio",
                        ))

                    yield TrialRecord(
                        subject=int(sub),
                        session=1,
                        trial=int(trial),
                        condition=mode,     # "natural" or "reverse"
                        ns_type="eeg",
                        stimulus=stimuli,
                        neural_data_fn=self._make_eeg_loader(eeg_path),
                        structural_data_fn=None,
                        behavioural_data_fn=None,
                    )

    # ------------------------ Lazy loaders ------------------------

    @staticmethod
    def _make_eeg_loader(mat_path: str) -> Callable[[], BaseRaw]:
        return lambda: cnd.read_eeg(mat_path, "eegData")

    def _make_env_loader(self, trial: int, reverse: bool) -> Callable[[], Dict[str, Any]]:
        env_path = os.path.join(self.download_dir, "Natural Speech", "Stimuli", "Envelopes", f"audio{trial}_128Hz.mat")

        def _loader() -> Dict[str, Any]:
            if not os.path.exists(env_path):
                raise FileNotFoundError(f"Envelope not found: {env_path}")
            mat = read_mat(env_path)
            if "env" not in mat:
                raise KeyError(f"'env' not found in {env_path}")
            env = np.asarray(mat["env"], dtype=float).squeeze()
            if reverse:
                duration = self._wav_duration(trial)
                if duration is None:  # no audio: mirror about the envelope's own length
                    env = env[::-1]
                else:  # mirror about the wav's duration: sample j of the reversed envelope is at time duration - j/fs
                    t = np.arange(int(np.ceil(duration * 128))) / 128
                    env = np.interp(duration - t, np.arange(len(env)) / 128, env)
            return {"fs": 128, "data": env[None, :].astype(np.float32)}
        return _loader

    def _make_audio_loader(self, trial: int, reverse: bool) -> Callable[[], Dict[str, Any]]:
        path = os.path.join(self.audio_dir, WAV.format(trial))

        def _loader() -> Dict[str, Any]:
            data, fs = read_wav(path)
            # checked in natural orientation (the shipped envelopes are of the wav, exactly: notes.md)
            env = self._make_env_loader(trial=trial, reverse=False)()
            r, lag = envelope_match(data, fs, env["data"][0], env["fs"])
            log.info("broderick2019_natural: %s vs the shipped envelope: r = %.3f at lag %d samples, envelope "
                     "%.2f samples longer", os.path.basename(path), r, lag,
                     env["data"].shape[1] - data.shape[1] * env["fs"] / fs)
            if r < MIN_R or abs(lag) > MAX_LAG:
                raise ValueError(f"{path} does not match audio{trial}_128Hz.mat (r = {r:.3f} at lag {lag} samples)")
            if reverse:
                data = np.ascontiguousarray(data[:, ::-1])
            return {"fs": fs, "data": data}
        return _loader

    def _wav_duration(self, trial: int) -> float | None:
        """Duration (s) of audio{trial}.wav, or None without audio."""
        if self.audio_dir is None:
            return None
        import soundfile
        info = soundfile.info(os.path.join(self.audio_dir, WAV.format(trial)))
        return info.frames / info.samplerate

    def _make_textgrid_loader(self, run: int, reverse: bool = False) -> Callable[[], str]:
        mat_path = os.path.join(self.download_dir, "Natural Speech", "Stimuli", "Text", f"Run{run}.mat")

        def _loader() -> str:
            duration = None
            if reverse:  # words of the reversed audio: mirrored about the wav's duration (else the envelope's)
                duration = self._wav_duration(run)
                if duration is None:
                    env = self._make_env_loader(trial=run, reverse=False)()
                    duration = env["data"].shape[1] / env["fs"]
            return cnd.words_textgrid(mat_path, reverse_duration=duration)
        return _loader


def envelope_match(audio: np.ndarray, fs: int, env: np.ndarray, env_fs: int,
                   max_lag_s: float = 1.0) -> tuple[float, int]:
    """
    Peak normalised cross-correlation (r, lag in envelope samples; lag > 0: the audio is late) of the audio's
    Hilbert envelope at env_fs with a shipped envelope, searched over +-max_lag_s (wider than MAX_LAG, so that a
    mismatch reports its real lag).
    """
    x = audio.astype(float).mean(axis=0)
    a = np.abs(hilbert(x, N=next_fast_len(len(x))))[:len(x)]
    a = resample_poly(a, int(env_fs), int(fs))
    m = min(len(a), len(env))
    a, e = a[:m] - a[:m].mean(), np.asarray(env[:m], float) - np.mean(env[:m])
    n = next_fast_len(2 * m)
    xc = irfft(rfft(a, n) * np.conj(rfft(e, n)), n) / (np.linalg.norm(a) * np.linalg.norm(e))
    k = int(round(max_lag_s * env_fs))
    lags = np.r_[np.arange(0, k + 1), np.arange(-k, 0)]
    i = int(np.argmax(xc[lags]))
    return float(xc[lags][i]), int(lags[i])


ADAPTOR = Broderick2019NaturalAdapter
