"""
Cache per subject the validator's low-tier arrays (64 Hz, 0.5-8 Hz, z-scored, average reference, bads interpolated
where possible) plus the envelope of every stimulus of the trial and of their mixture (sum of the waveforms).

    python -I extract.py <dataset> [n_jobs] [n_subjects] [standardised folder]

Writes tmp/review/<dataset>/investigation/cache/sub-<s>.pkl (resumable: existing files are skipped).
Same loading as cnsp_datasets.validate (run2-validation worktree), so the numbers match validation.json.
"""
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
from cnsp_datasets.validate.checks import LOW, _subject_bads  # noqa: E402
from cnsp_datasets.validate.load import bandpass, group_by_subject, load_neural, resampled, stimulus_feature  # noqa: E402

# env overrides for a broader-band cache (e.g. INV_FS=128 INV_BAND=1,15 INV_CACHE=cache128)
FS = int(os.environ.get("INV_FS", LOW["fs"]))
BAND = tuple(float(v) for v in os.environ.get("INV_BAND", ",".join(map(str, LOW["band"]))).split(","))
CACHE = os.environ.get("INV_CACHE", "cache")


def mixture_envelope(stims, fs):
    """Envelope (validator steps) of the summed waveforms (channel mean) of the trial's audio stimuli."""
    datas = [s.data_fn() for s in stims]
    arrs = [np.atleast_2d(get_stim_array(d)).astype(float).mean(0) for d in datas]
    n = min(len(a) for a in arrs)
    mix = {"fs": datas[0]["fs"], "data": np.sum([a[:n] for a in arrs], 0)}
    for step in (HilbertEnvelope(), ResampleStimulus(fs)):
        mix = step.run(mix)
    return np.atleast_2d(get_stim_array(mix)).astype(float).mean(0)


def one_subject(subject, records, out, cache):
    path = out / f"sub-{subject}.pkl"
    if path.exists():
        return f"{subject}: cached"
    bads = _subject_bads(records)
    trials = []
    for rec in records:
        stims = [s for s in rec.stimulus if s.modality == "audio" and s.feature_name in ("audio", "envelope")]
        if not stims:
            continue
        stims.sort(key=lambda s: not s.is_attended)
        try:
            raw = load_neural(rec, "eeg", "average", subject_bads=bads)
            x, fs = resampled(raw, FS)
            envs = [stimulus_feature(s, "low", fs, cache) for s in stims]
            if len(stims) > 1 and all(s.feature_name == "audio" for s in stims):
                envs.append(mixture_envelope(stims, fs))
            n_raw = x.shape[1]
            trials.append(dict(
                session=rec.session, trial=rec.trial, condition=rec.condition, ch_names=raw.ch_names, fs=fs,
                n_neural=n_raw, x=zscore(bandpass(x, BAND, fs), axis=-1).astype(np.float32),
                env_raw=[e.astype(np.float32) for e in envs],
                stim_names=[s.name for s in stims], attended=[bool(s.is_attended) for s in stims],
                mixture=len(envs) > len(stims)))
        except Exception as e:  # noqa: BLE001
            print(f"{subject} trial {rec.trial}: {e}", flush=True)
    with open(path.with_suffix(".tmp"), "wb") as f:
        pickle.dump(dict(subject=subject, trials=trials), f)
    path.with_suffix(".tmp").rename(path)
    return f"{subject}: {len(trials)} trials"


def main():
    dataset = sys.argv[1]
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    out = R / dataset / "investigation" / CACHE
    out.mkdir(parents=True, exist_ok=True)
    n_sub = int(sys.argv[3]) if len(sys.argv) > 3 else None
    folder = sys.argv[4] if len(sys.argv) > 4 else "standardised"  # e.g. a reference dataset's run2 folder
    src = open_source(R / dataset / "run2" / folder)
    keep = os.environ.get("INV_SUBJECTS")  # comma-separated subject ids to keep (default: all)
    records = src.iter_trials()
    if keep:
        records = (r for r in records if str(r.subject) in keep.split(","))
    subjects = group_by_subject(records, n_sub)
    cache = {}
    with ThreadPoolExecutor(n_jobs) as ex:
        for msg in ex.map(lambda kv: one_subject(kv[0], kv[1], out, cache), subjects.items()):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
