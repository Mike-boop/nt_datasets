"""
extract.py in one pass for two caches (I/O-bound NFS: read each trial once):
- cache/    64 Hz, 0.5-8 Hz (validator low tier), as extract.py;
- cache128/ 128 Hz, 1-15 Hz (skipped when the native rate is < 100 Hz).
Extra per trial: 'prov' (the sidecar Provenance dict) and, for multi-channel (stereo) audio, the per-channel
envelopes appended after the channel-mean one (stim_names '<name>', '<name>#ch0', '<name>#ch1'; 'env_layout').

    python -I extract_multi.py <dataset> [n_jobs] [folder]
"""
import glob
import json
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
sys.path.insert(0, str(Path(__file__).parent))
from paths import R  # noqa: E402  (also puts the repository on sys.path)

import numpy as np  # noqa: E402
from scipy.stats import zscore  # noqa: E402

from cnsp_datasets.preprocess.base import get_stim_array  # noqa: E402
from cnsp_datasets.preprocess.stimulus import HilbertEnvelope, ResampleStimulus  # noqa: E402
from cnsp_datasets.reader import open_source  # noqa: E402
from cnsp_datasets.validate.checks import _subject_bads  # noqa: E402
from cnsp_datasets.validate.load import bandpass, group_by_subject, load_neural, resampled  # noqa: E402

SPECS = [("cache", 64, (0.5, 8.0)), ("cache128", 128, (1.0, 15.0))]
_ENV = {}


def envelopes(stim, fs):
    """[channel-mean envelope, per-channel envelopes if > 1 channel] at fs (validator steps), cached."""
    key = (stim.name, stim.feature_name, fs)
    if key not in _ENV:
        data = stim.data_fn()
        steps = [ResampleStimulus(fs)]
        if stim.feature_name == "audio":
            steps.insert(0, HilbertEnvelope())
        for step in steps:
            data = step.run(data)
        a = np.atleast_2d(get_stim_array(data)).astype(float)
        if a.shape[0] > a.shape[1]:
            a = a.T
        _ENV[key] = [a.mean(0)] + ([a[i] for i in range(a.shape[0])] if 1 < a.shape[0] <= 4 else [])
    return _ENV[key]


def sidecar(base, rec):
    sub = f"{int(rec.subject):03d}" if str(rec.subject).isdigit() else f"*{rec.subject}"
    ses = f"{int(rec.session):03d}" if str(rec.session).isdigit() else f"*{rec.session}"
    pat = f"{base}/sub-{sub}/ses-{ses}/*/*_run-{int(rec.trial):03d}_*.json"
    hits = [h for h in glob.glob(pat) if not h.endswith("coordsystem.json")
            and Path(h).parts[-4].lstrip("sub-").lstrip("0") == str(rec.subject).lstrip("0")]
    if len(hits) != 1:
        return {}
    return json.loads(Path(hits[0]).read_text()).get("Provenance", {})


def one_subject(subject, records, base, outs):
    paths = [o / f"sub-{subject}.pkl" for o in outs]
    if all(p.exists() for p in paths):
        return f"{subject}: cached"
    bads = _subject_bads(records)
    trials = {o: [] for o in outs}
    for rec in records:
        stims = [s for s in rec.stimulus if s.modality == "audio" and s.feature_name in ("audio", "envelope")]
        if not stims:
            continue
        stims.sort(key=lambda s: not s.is_attended)
        try:
            raw = load_neural(rec, "eeg", "average", subject_bads=bads)
            prov = sidecar(base, rec)
            for o, (name, fs0, band) in zip(outs, SPECS):
                x, fs = resampled(raw, fs0)
                if fs < 2 * band[1] + 5:
                    continue
                envs, names, layout = [], [], []
                for s in stims:
                    e = envelopes(s, fs)
                    envs += e
                    names += [s.name] + [f"{s.name}#ch{i}" for i in range(len(e) - 1)]
                    layout += [len(e)]
                trials[o].append(dict(
                    session=rec.session, trial=rec.trial, condition=rec.condition, ch_names=raw.ch_names, fs=fs,
                    n_neural=x.shape[1], x=zscore(bandpass(x, band, fs), axis=-1).astype(np.float32),
                    env_raw=[e.astype(np.float32) for e in envs], stim_names=names,
                    attended=[bool(s.is_attended) for s in stims], env_layout=layout, mixture=False, prov=prov))
        except Exception as e:  # noqa: BLE001
            print(f"{subject} trial {rec.trial}: {e!r}", flush=True)
    for o, p in zip(outs, paths):
        if not trials[o]:
            continue
        with open(p.with_suffix(".tmp"), "wb") as f:
            pickle.dump(dict(subject=subject, trials=trials[o]), f)
        p.with_suffix(".tmp").rename(p)
    return f"{subject}: {len(trials[outs[0]])} trials"


def main():
    dataset = sys.argv[1]
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    folder = sys.argv[3] if len(sys.argv) > 3 else "standardised"
    base = R / dataset / "run2" / folder
    outs = [R / dataset / "investigation" / name for name, _, _ in SPECS]
    for o in outs:
        o.mkdir(parents=True, exist_ok=True)
    subjects = group_by_subject(open_source(base).iter_trials(), None)
    with ThreadPoolExecutor(n_jobs) as ex:
        for msg in ex.map(lambda kv: one_subject(kv[0], kv[1], base, outs), subjects.items()):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
