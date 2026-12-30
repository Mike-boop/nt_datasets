"""li2022 marker survey: per subject, the D/S/E markers of each trial, their 20-sample quantisation, S-D gaps,
E-S durations vs the wav durations (identity order for S1-S8, the authors' scut_suf_order for S9-S17, and the best
permutation found by duration matching), SegmentCount and recording length. Writes markers.csv and a figure.
usage: markers.py <extracted_dir> <out_dir>"""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402
import soundfile as sf  # noqa: E402

EX, OUT = sys.argv[1:3]
SUF = np.array([24, 8, 32, 31, 7, 15, 29, 6, 12, 26, 9, 1, 5, 28, 20, 11, 30, 21, 2, 4, 10, 13, 17, 25, 14, 22, 23, 19,
                16, 27, 18, 3])  # authors' db/SCUT.py, 1-based wav numbers for S9-S17
wav = {}
for p in glob.glob(f"{EX}/hrtf/Trail*.wav"):
    i = sf.info(p)
    wav[int(os.path.basename(p)[5:-4])] = i.frames / i.samplerate
for p in glob.glob(f"{EX}/clean/clean/Trail*.wav"):
    i = sf.info(p)
    assert abs(i.frames / i.samplerate - wav[int(os.path.basename(p)[5:-4])]) < 1e-9, p
W = np.array([wav[k] for k in range(1, 33)])
rows = []
for s in range(1, 18):
    files = sorted(glob.glob(f"{EX}/S{s}/**/S{s}*.mat", recursive=True))
    pos, where = {}, {}
    for f in files:
        m = sio.loadmat(f, variable_names=["Markers", "SampleRate", "SegmentCount", "t"])
        n = m["t"].size
        mk = [(str(np.ravel(e["Description"])[0]) if np.size(e["Description"]) else "",
               int(np.ravel(e["Position"])[0]), str(np.ravel(e["Type"])[0])) for e in m["Markers"][0]]
        tr = [d for d, _, _ in mk if d.startswith("trail")]
        print(f"S{s} {os.path.basename(f)}: fs {m['SampleRate'].item()} segments {m['SegmentCount'].item()} "
              f"n {n} ({n / 6e4:.1f} min) markers {len(mk)} first {tr[:1]} last {tr[-1:]}; "
              f"non-trial {[x for x in mk if not x[0].startswith('trail')]}; mod20 {sorted({p % 20 for _, p, _ in mk})}")
        for d, p_, _ in mk:
            if d.startswith("trail"):
                if d in pos:
                    print("   duplicate", d)
                pos[d], where[d] = p_, (os.path.basename(f), n)
    for k in range(1, 33):
        d, st, e = (pos.get(f"trail{k}{c}") for c in "DSE")
        dur = (e - st) / 1000 if st and e else np.nan
        best = int(np.argmin(np.abs(W - dur))) + 1 if np.isfinite(dur) else -1
        fn, n = where.get(f"trail{k}S", ("", 0))
        rows.append(dict(subject=f"S{s}", trial=k, file=fn, D=d, S=st, E=e, S_minus_D=(st - d) if d and st else None,
                         dur=dur, wav_identity=W[k - 1], wav_suf=W[SUF[k - 1] - 1], best_wav=best,
                         err_best_ms=1e3 * (dur - W[best - 1]) if best > 0 else np.nan,
                         end_past_recording=bool(e and e > n)))
with open(f"{OUT}/markers.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
fig, axs = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
for s in sorted({r["subject"] for r in rows}, key=lambda x: int(x[1:])):
    R = [r for r in rows if r["subject"] == s]
    ref = np.array([r["wav_identity"] if int(s[1:]) <= 8 else r["wav_suf"] for r in R])
    dur = np.array([r["dur"] for r in R])
    axs[0].plot([r["trial"] for r in R], 1e3 * (dur - ref), ".-", label=s, lw=0.6)
    axs[1].plot(ref, 1e3 * (dur - ref), ".", ms=4)
    axs[2].plot([r["trial"] for r in R], [r["S_minus_D"] for r in R], ".-", lw=0.6)
axs[0].set(xlabel="EEG trial", ylabel="(E-S) - wav duration (ms)", title="marker duration error (authors' order)")
axs[1].set(xlabel="wav duration (s)", ylabel="(E-S) - wav (ms)", title="error vs length (drift would slope)")
axs[2].set(xlabel="EEG trial", ylabel="S - D (samples = ms)", title="gap between D and S markers")
axs[0].legend(fontsize=6, ncol=3)
fig.savefig(f"{OUT}/markers_duration_error.png", dpi=110)
