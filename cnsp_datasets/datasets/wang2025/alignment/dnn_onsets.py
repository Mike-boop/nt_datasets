"""
Build dnn_onsets.csv: per-section onset shifts from the accou2023 match-mismatch classifier, read by the adaptor
(onset="dnn", the default; notes.md section 16). Input: a standardisation made with onset="none" (onsets.csv, +164
ppm drift corrected); torch is needed.

    python -m cnsp_datasets.datasets.wang2025.alignment.dnn_onsets <standardised dir> <fs128_1020-64_broadband.pt>
        [--out CSV] [--cache DIR]

Per section (as data_campaign/scripts/dnn_offsets.py): the EEG with the classifier's own steps (64-channel 10-20
interpolation, 128 Hz) and the sound as played (the single talker, or `mix` in mixed sections) with its stimulus steps
(Hilbert envelope, 128 Hz), both z-scored and cut to the shorter; scores at lags -0.5..+0.5 s
(align/scan.py:lag_scores, 5-s windows, 1-s hop), averaged over windows. dnn_offset_ms = the sub-sample peak of that
curve (lag_scores sign: negative = the EEG response is later than in accou2023); z = (peak - median) / SD of the curve;
onset_shift_s = -dnn_offset_ms / 1000, i.e. the sound started that much after the onsets.csv onset. Circular: the
shifts come from the EEG they correct.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import zscore

from cnsp_datasets.align.scan import lag_scores, peak_offset
from cnsp_datasets.align.specs import load_classifier
from cnsp_datasets.preprocess.base import get_stim_array
from cnsp_datasets.preprocess.neural import ResampleNeural
from cnsp_datasets.reader import DefaultSource

DNN_ONSETS = os.path.join(os.path.dirname(__file__), "dnn_onsets.csv")
MAX_LAG_S, HOP_S = 0.5, 1.0


def prepare(record, spec) -> tuple[np.ndarray, np.ndarray]:
    """z-scored EEG (64, n) and played-sound envelope (1, n) at the classifier's rate."""
    raw = record.neural_data_fn()
    raw.load_data(verbose="ERROR")
    raw.pick("eeg")
    if raw.info["sfreq"] != spec.fs:
        raw = ResampleNeural(spec.fs).run(raw)
    for step in spec.eeg_steps():
        raw = step.run(raw)
    played = next((s for s in record.stimulus if s.is_attended), None)
    name = played.name if played else "mix"
    stim = next(s for s in record.stimulus if s.name == name and s.feature_name == "audio").data_fn()
    data = {"fs": stim["fs"], "data": np.atleast_2d(get_stim_array(stim)).astype(float)}
    for step in spec.stim_steps():
        data = step.run(data)
    env = np.atleast_2d(get_stim_array(data)).mean(0, keepdims=True)
    eeg = raw.get_data()
    n = min(eeg.shape[1], env.shape[1])
    return zscore(eeg[:, :n], axis=-1).astype(np.float32), zscore(env[:, :n], axis=-1).astype(np.float32)


def section_curve(record, model, spec, device: str) -> np.ndarray:
    """Window-mean classifier score per lag."""
    lags = np.arange(-round(MAX_LAG_S * spec.fs), round(MAX_LAG_S * spec.fs) + 1)
    eeg, env = prepare(record, spec)
    scores, _ = lag_scores(model, eeg, env, lags, round(spec.segment_length * spec.fs), round(HOP_S * spec.fs),
                           device=device)
    return scores.mean(1)


def row(record, curve: np.ndarray, fs: float) -> dict:
    """One dnn_onsets.csv row from a section's curve (lags centred on 0)."""
    offset_ms = round(float(1e3 * (peak_offset(curve) - (len(curve) - 1) / 2) / fs), 1)
    z = float((curve.max() - np.median(curve)) / curve.std())
    return dict(sub=f"sub-{record.subject:02d}", pos=record.trial, condition=record.condition,
                dnn_offset_ms=offset_ms, z=round(z, 2), onset_shift_s=round(-offset_ms / 1e3, 4))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("standardised")
    ap.add_argument("model")
    ap.add_argument("--out", default=DNN_ONSETS)
    ap.add_argument("--cache", help="directory for per-section curves (resumable)")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, spec, _ = load_classifier(args.model, device)
    rows = []
    for r in DefaultSource(args.standardised).iter_trials():
        path = args.cache and os.path.join(args.cache, f"sub-{r.subject:02d}_pos-{r.trial}.npy")
        if path and os.path.exists(path):
            curve = np.load(path)
        else:
            curve = section_curve(r, model, spec, device)
            if path:
                os.makedirs(args.cache, exist_ok=True)
                np.save(path, curve)
        rows.append(row(r, curve, spec.fs))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).sort_values(["sub", "pos"]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
