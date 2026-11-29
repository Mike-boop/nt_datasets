"""
Independent onset/drift grid for every bentum2023 block of one condition (dialogues 900 s, stories ~717 s, news ~257 s), as a cross-check of
playground/bentum2023/full_run.py, using a different classifier (fs128_1020-64_broadband, 128 Hz) and only the
cnsp_datasets.align primitives.

Per block (EEG without drift correction, cut at the onset marker):
  - lag scan +/-500 ms (5 s windows, 1 s hop), joint onset x drift fit on a -150..150 ppm grid (joint_fit),
    jackknife SEs over 10 chunks;
  - nulls: the same fit against N_NULL other dialogues' envelopes;
  - conclusive if the real fit's best mean score beats every null's AND drift SE <= MAX_DRIFT_SE ppm AND the drift
    is not within 10 ppm of the grid edge.
Per recording (one .vhdr per subject): blocks that are not conclusive get the recording's drift pooled over its
null-beating blocks (pooled_drift: one drift, per-block onsets) and their own onset at that drift, or the
recording's mean onset if they do not beat their nulls ("session"); with no null-beating block, the marker drift and
onset 0 ("markers").
Sign as joint_fit: drift_ppm and onset in lag_scores' convention (negative onset = EEG response later than in
accou2023). Cached per block; restartable.
Usage: grid_align.py <out_dir> [--condition spontaneous-dialogue|read-aloud-story|news-broadcast] [--limit N]
Nulls are other stimuli of the same condition; a "session" is one EEG recording (.vhdr).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import zscore

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
PLAYGROUND = Path(os.environ.get("CNSP_PLAYGROUND", paths.REPO / "playground"))  # untracked (.gitignore)
from cnsp_datasets.align.scan import joint_fit, lag_scores, pooled_drift
from cnsp_datasets.align.specs import load_classifier
from cnsp_datasets.datasets.bentum2023.adaptor import Bentum2023Adapter
from cnsp_datasets.preprocess.base import get_stim_array
from cnsp_datasets.preprocess.neural import ResampleNeural

BENTUM = str(paths.R.parents[1] / "bentum2023/downloaded")  # the download, next to tmp/review
MODEL = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else str(PLAYGROUND / "accou2023/classifiers/fs512_1020-64_broadband.pt")
MAX_LAG_S, HOP_S, N_NULL, MAX_DRIFT_SE = 0.5, 1.0, 3, 10.0
GRID = np.arange(-150, 150.5, 0.5)

out = Path(sys.argv[1])
condition = sys.argv[sys.argv.index("--condition") + 1] if "--condition" in sys.argv else "spontaneous-dialogue"
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
(out / "cache").mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
model, spec, _ = load_classifier(MODEL, device)
FS, SEG = spec.fs, round(spec.segment_length * spec.fs)
LAGS = np.arange(-round(MAX_LAG_S * FS), round(MAX_LAG_S * FS) + 1)

adaptor = Bentum2023Adapter(BENTUM, drift_correction=None)
marker = Bentum2023Adapter(BENTUM, drift_correction="recording").drift
recs = sorted([r for r in adaptor.parse() if r.condition == condition], key=lambda r: (r.subject, r.trial))


def envelope(r):
    data = r.stimulus[0].data_fn()
    data = {"fs": data["fs"], "data": np.atleast_2d(get_stim_array(data)).astype(float)}
    for step in spec.stim_steps():
        data = step.run(data)
    return zscore(np.atleast_2d(get_stim_array(data)).mean(0, keepdims=True), axis=-1).astype(np.float32)


envs = {}
for r in recs:  # all dialogues, also with --limit, so there are always nulls
    if r.stimulus[0].name not in envs:
        envs[r.stimulus[0].name] = envelope(r)
names = sorted(envs)
recs = recs[:limit] if limit else recs
print(f"{condition}: {len(recs)} blocks, {len(names)} stimuli; device {device}", flush=True)


def recording(r):
    """The block's .vhdr, from its EEG loader's closure (the adaptor does not expose it otherwise)."""
    fn = r.neural_data_fn
    path = dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__)))["vhdr_path"]
    return os.path.relpath(path, BENTUM)


def fit(eeg, story):
    n = min(eeg.shape[1], story.shape[1])
    scores, starts = lag_scores(model, eeg[:, :n], story[:, :n], LAGS, SEG, round(HOP_S * FS), device=device)
    return joint_fit(scores, starts, LAGS, FS, SEG, drift_grid_ppm=GRID)


rows = []
for i, r in enumerate(recs):
    name = r.stimulus[0].name
    path = out / "cache" / f"sub-{r.subject:02d}_trial-{r.trial:02d}.npz"
    if not path.exists():
        t0 = time.time()
        try:
            raw = r.neural_data_fn()
            raw.load_data(verbose="ERROR")
            raw.pick("eeg")
            raw = ResampleNeural(FS).run(raw)
            for step in spec.eeg_steps():
                raw = step.run(raw)
            eeg = zscore(raw.get_data(), axis=-1).astype(np.float32)
            real = fit(eeg, envs[name])
            others = [n for n in names if n != name]
            rng = np.random.default_rng(r.subject * 100 + r.trial)
            nulls = [fit(eeg, envs[n]) for n in rng.choice(others, N_NULL, replace=False)]
        except Exception as e:  # noqa: BLE001 - logged and skipped
            print(f"{i + 1}/{len(recs)} sub-{r.subject} trial-{r.trial} FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        res = dict(subject=r.subject, trial=r.trial, dialogue=name,
                   recording=recording(r), marker_drift_ppm=1e6 * marker.drift(recording(r)),
                   drift_ppm=real["drift_ppm"], drift_se=real["drift_se"],
                   onset_ms=1e3 * real["onset"] / FS, onset_se_ms=1e3 * real["onset_se"] / FS,
                   score=float(real["surface"].max()), null_scores=[float(n["surface"].max()) for n in nulls],
                   null_drifts=[n["drift_ppm"] for n in nulls], n_windows=real["n_windows"])
        np.savez(path, meta=json.dumps(res), **{k: real[k] for k in ("surface", "centre_lags", "drift_grid_ppm",
                                                                     "t_centre", "n_windows")})
        print(f"{i + 1}/{len(recs)} sub-{r.subject} trial-{r.trial}: drift {res['drift_ppm']:+.1f} +/- "
              f"{res['drift_se']:.1f} ppm, onset {res['onset_ms']:+.1f} ms, score {res['score']:.2f} vs null max "
              f"{max(res['null_scores']):.2f} ({time.time() - t0:.0f} s)", flush=True)
    d = np.load(path)
    rows.append(dict(json.loads(str(d["meta"])), fit={k: d[k] for k in d.files if k != "meta"}))

df = pd.DataFrame(rows)
df["beats_null"] = df.score > df.null_scores.apply(max)
df["conclusive"] = (df.beats_null & (df.drift_se <= MAX_DRIFT_SE) & (df.drift_ppm.abs() < GRID.max() - 10)  # not at the grid edge
                    & (df.drift_ppm.abs() >= 0.5))  # fits that collapse to 0 ppm are degenerate
final = []
for _, g in df.groupby("recording"):
    usable = g[g.beats_null]
    pooled = pooled_drift([b.fit for _, b in usable.iterrows()], FS) if len(usable) else None
    session_onset = dict(zip(usable.index, 1e3 * pooled["onsets"] / FS)) if pooled else {}
    for idx, b in g.iterrows():
        if b.conclusive:
            final.append((b.drift_ppm, b.onset_ms, "block", np.nan))
        elif pooled:  # session drift; the block's own onset at that drift if it beats its nulls, else the session mean
            onset = session_onset.get(idx, float(np.mean(list(session_onset.values()))))
            final.append((pooled["drift_ppm"], onset, "session", pooled["drift_se"]))
        else:
            final.append((np.nan, np.nan, "markers", np.nan))
df[["final_drift_ppm", "final_onset_ms", "level", "session_drift_se"]] = final
df.drop(columns=["null_scores", "null_drifts", "fit"]).to_csv(out / "grid_align.csv", index=False)
print("\n=== summary", flush=True)
print(df.level.value_counts().to_string(), flush=True)
c = df[df.conclusive]
print(f"conclusive blocks: {len(c)}/{len(df)}; drift median {c.drift_ppm.median():+.1f} ppm "
      f"(IQR {c.drift_ppm.quantile(.25):+.1f} .. {c.drift_ppm.quantile(.75):+.1f}); onset median "
      f"{c.onset_ms.median():+.1f} ms (IQR {c.onset_ms.quantile(.25):+.1f} .. {c.onset_ms.quantile(.75):+.1f})", flush=True)
