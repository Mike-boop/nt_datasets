"""
bentum2023: forward TRFs with the marker-based drift correction (the adaptor's default) vs the classifier grid
alignment (tmp/review/bentum2023/grid_align, fs128_1020-64_broadband), per condition and band.

Versions of each block's EEG (all cut at the onset marker, average reference, Fp2 excluded):
    markers     drift from the onset/end markers per recording (adaptor drift_correction="recording")
    grid_drift  the grid's final drift (block or recording level), onset left at the marker
    grid        the grid's final drift and onset
Blocks the grid could not align ("markers" level) are skipped in all versions, so the versions see the same blocks.
TRF statistics per block are cached (restartable); the summary pools them per subject, fits ridge TRFs (as
playground/bentum2023/full_run.py) and scores leave-one-subject-out prediction r.

    python bentum_trf_compare.py <out_dir> [--summary-only]
"""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "2")
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402
PLAYGROUND = Path(os.environ.get("CNSP_PLAYGROUND", paths.REPO / "playground"))  # untracked (.gitignore)
sys.path.insert(0, str(PLAYGROUND / "bentum2023"))  # full_run.py (untracked playground)
import full_run as fr  # noqa: E402

GRID = paths.R / "bentum2023/grid_align"
CONDITIONS = {"spontaneous-dialogue": GRID / "grid_align.csv", "read-aloud-story": GRID / "read-aloud-story/grid_align.csv",
              "news-broadcast": GRID / "news-broadcast/grid_align.csv"}
VERSIONS = ("markers", "grid_drift", "grid")
N_WORKERS = 10
_STATE = {}


def eeg_of(r):
    r = r.copy()
    r.info["bads"] = []
    r.drop_channels([c for c in fr.TRF_EXCLUDE if c in r.ch_names])
    r.set_eeg_reference("average", verbose="ERROR")
    r.pick("eeg")
    return r.get_data()


def block(args):
    key, cond, drift_ppm, onset_ms, path = args
    t0 = time.time()
    try:
        from cnsp_datasets.datasets.bentum2023.drift import to_audio_clock
        record = _STATE["records"][key]
        raw = record.neural_data_fn()
        raw.load_data(verbose="ERROR")
        fs = raw.info["sfreq"]
        preds = fr._predictors(record.stimulus[0].name, record)
        marker = _STATE["marker"].drift(_STATE["vhdr"][key], "recording")
        spans0 = list(zip(raw.annotations.onset, raw.annotations.duration))
        out = {"marker_drift_ppm": marker * 1e6, "grid_drift_ppm": drift_ppm, "grid_onset_ms": onset_ms}
        for version in VERSIONS:
            if version == "markers":
                r = fr.mne_from(raw, to_audio_clock(raw.get_data(), marker))
                spans = [(o / (1 + marker), d / (1 + marker)) for o, d in spans0]
            else:
                r = fr._aligned_raw(raw, drift_ppm, onset_ms / 1000 if version == "grid" else 0.0)
                spans = list(zip(r.annotations.onset, r.annotations.duration))
            eeg = eeg_of(r)
            for band in fr.TRF_BANDS:
                acf, xty, yty, n = fr._trf_stats(eeg, spans, fs, preds[band], band)
                out[f"acf|{version}|{band}"], out[f"xty|{version}|{band}"] = acf, xty
                out[f"yty|{version}|{band}"], out[f"n|{version}|{band}"] = yty, n
        np.savez(path, **out)
        return key, None, time.time() - t0
    except Exception as e:  # noqa: BLE001 - logged and skipped
        return key, f"{type(e).__name__}: {e}", time.time() - t0


def compute(out):
    from cnsp_datasets.datasets.bentum2023.adaptor import Bentum2023Adapter
    adaptor = Bentum2023Adapter(fr.BENTUM_DIR, drift_correction=None)
    _STATE["marker"] = Bentum2023Adapter(fr.BENTUM_DIR, drift_correction="recording").drift
    recs = {(r.condition, r.subject, r.trial): r for r in adaptor.parse() if r.condition in CONDITIONS}
    _STATE["records"] = recs
    _STATE["vhdr"] = {}
    fr._W["predictors"] = {}
    jobs = []
    for cond, csv in CONDITIONS.items():
        g = pd.read_csv(csv)
        g = g[g.level != "markers"]
        (out / cond).mkdir(parents=True, exist_ok=True)
        for _, b in g.iterrows():
            key = (cond, int(b.subject), int(b.trial))
            _STATE["vhdr"][key] = b.recording
            path = out / cond / f"sub-{key[1]:02d}_trial-{key[2]:02d}.npz"
            if key in recs and not path.exists():
                jobs.append((key, cond, float(b.final_drift_ppm), float(b.final_onset_ms), path))
    # sanity check: the grid's resampling with the marker drift (sign flipped, onset 0) equals the adaptor's
    k = jobs[0][0] if jobs else None
    if k:
        from cnsp_datasets.datasets.bentum2023.drift import to_audio_clock
        raw = recs[k].neural_data_fn()
        raw.load_data(verbose="ERROR")
        raw.crop(0, 60)
        m = _STATE["marker"].drift(_STATE["vhdr"][k], "recording")
        a, b = to_audio_clock(raw.get_data(), m), fr._aligned_raw(raw, -m * 1e6, 0.0).get_data()
        n = min(a.shape[1], b.shape[1]) - 1000
        print(f"sign check on {k}: marker {m * 1e6:+.1f} ppm; max |adaptor - grid(-marker)| / sd = "
              f"{np.abs(a[:, 1000:n] - b[:, 1000:n]).max() / a.std():.2e}", flush=True)
    print(f"{len(jobs)} blocks to compute", flush=True)
    with mp.get_context("fork").Pool(N_WORKERS, maxtasksperchild=20) as pool:
        for i, (key, err, dt) in enumerate(pool.imap_unordered(block, jobs)):
            print(f"{i + 1}/{len(jobs)} {key}: {'FAILED ' + err if err else 'done'} ({dt:.0f} s)", flush=True)


def summary(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.linalg import solve, toeplitz
    colours = {"markers": "#2a78d6", "grid_drift": "#a3a29c", "grid": "#e0702a"}
    rows = []
    fig, axes = plt.subplots(len(fr.TRF_BANDS), len(CONDITIONS), figsize=(15, 10), squeeze=False)
    for j, cond in enumerate(CONDITIONS):
        files = sorted((out / cond).glob("*.npz"))
        subs = [int(p.name[4:6]) for p in files]
        for i, band in enumerate(fr.TRF_BANDS):
            lo, hi, bfs, (l0, l1) = fr.TRF_BANDS[band]
            lags = np.arange(round(l0 * bfs), round(l1 * bfs) + 1) / bfs * 1000
            ax = axes[i, j]
            for version in VERSIONS:
                acf, xty, yty = {}, {}, {}
                for p, s in zip(files, subs):
                    d = np.load(p)
                    acf[s] = acf.get(s, 0) + d[f"acf|{version}|{band}"]
                    xty[s] = xty.get(s, 0) + d[f"xty|{version}|{band}"]
                    yty[s] = yty.get(s, 0) + d[f"yty|{version}|{band}"]
                A, B = toeplitz(sum(acf.values())), sum(xty.values())
                lam = fr.TRF_ALPHA * np.trace(A) / len(A)
                w = solve(A + lam * np.eye(len(A)), B, assume_a="pos")
                r = []
                for s in acf:  # leave one subject out
                    Ak = toeplitz(acf[s])
                    W = solve(A - Ak + lam * np.eye(len(A)), B - xty[s], assume_a="pos")
                    num = (W * xty[s]).sum(0)
                    den = np.sqrt(np.einsum("lc,lm,mc->c", W, Ak, W) * yty[s])
                    r.append(float(np.mean(num / den)))
                rows.append(dict(condition=cond, band=band, version=version, n_subjects=len(acf), n_blocks=len(files),
                                 r_median=float(np.median(r)), r_mean=float(np.mean(r)),
                                 peak_ms=float(lags[np.argmax(np.sqrt((w ** 2).mean(1)))]), r_per_subject=r))
                ax.plot(lags, np.sqrt((w ** 2).mean(1)), color=colours[version], lw=1.5,
                        label=f"{version} (r {np.median(r):.4f})")
            ax.set_title(f"{cond}, {band} ({len(acf)} subjects, {len(files)} blocks)", fontsize=9)
            ax.legend(fontsize=7, frameon=False)
            ax.spines[["top", "right"]].set_visible(False)
            if i == len(fr.TRF_BANDS) - 1:
                ax.set_xlabel("lag (ms)")
            if j == 0:
                ax.set_ylabel("TRF RMS over channels")
    fig.suptitle("bentum2023 forward TRFs: marker drift vs grid alignment (legend: median leave-one-subject-out r)",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "trf_compare.png", dpi=110)
    d = pd.DataFrame(rows)
    # paired over subjects: grid minus markers
    for (cond, band), g in d.groupby(["condition", "band"], sort=False):
        m = np.array(g[g.version == "markers"].r_per_subject.iloc[0])
        for v in ("grid_drift", "grid"):
            x = np.array(g[g.version == v].r_per_subject.iloc[0]) - m
            d.loc[(d.condition == cond) & (d.band == band) & (d.version == v), "delta_vs_markers"] = float(np.median(x))
            d.loc[(d.condition == cond) & (d.band == band) & (d.version == v), "subjects_better"] = float((x > 0).mean())
    d.drop(columns="r_per_subject").to_csv(out / "trf_compare.csv", index=False, float_format="%.5f")
    print(d.drop(columns="r_per_subject").to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    if "--summary-only" not in sys.argv:
        compute(out)
    summary(out)
    print(f"=== done {time.ctime()}", flush=True)
