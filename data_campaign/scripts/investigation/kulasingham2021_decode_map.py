"""Verify trial -> wav mapping and onset with the MEG (kulasingham2021).

Per subject and file: backward model (good gradiometers, 1-8 Hz, 100 Hz, 40 PCs, lags 0-250 ms, ridge), trained
leave-one-epoch-out on the readme-assigned attended envelope over 0-18 s. Each held-out reconstruction is correlated
with every candidate attended envelope of that file type (rank of the assigned one) and with the assigned envelope
shifted by -500..+500 ms (10 ms steps); for cocktail trials also with the ignored (bg) envelope at lag 0."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import glob, json, os, sys
import mne
import numpy as np
from scipy.io import wavfile
from scipy.signal import hilbert, resample_poly, butter, sosfiltfilt

mne.set_log_level("ERROR")
root, out = sys.argv[1], sys.argv[2]
FS = 100
STIM = os.path.join(root, "stimuli")
# R2522 is male-first in the readme, female-first by its button presses (notes.md)
MALE_FIRST = ["R2566", "R2568", "R2571", "R2572", "R2574", "R2576", "R2579", "R2582", "R2584", "R2585", "R2588"]
if os.environ.get("SWAP"):  # control: swap the counterbalancing groups
    MALE_FIRST = sorted({os.path.basename(p) for p in glob.glob(os.path.join(sys.argv[1], "subject_data", "R*"))} - set(MALE_FIRST))
SINGLE = ["01jamesMATH", "02jamesLANG", "03kateMATH", "04kateLANG"]
COCKTAIL = ["05kateLANG", "06kateMATH", "07jamesLANG", "08jamesMATH", "09kateLANG", "10kateMATH", "11jamesLANG", "12jamesMATH"]
sos = butter(4, [1, 8], "bandpass", fs=FS, output="sos")


def env(path):
    fs, x = wavfile.read(path)
    e = np.abs(hilbert(x.astype(float)))
    assert fs == 22050
    e = resample_poly(e, 2, 441)  # 22050 -> 100 Hz
    return sosfiltfilt(sos, e)[:18 * FS]


def wav(block, kind, k):
    d = os.path.join(STIM, "single_speaker_stimuli" if block in SINGLE else "cocktail_party_stimuli", block)
    if kind == "single":
        return os.path.join(d, f"trial{k:02d}.wav")
    hits = glob.glob(os.path.join(d, f"{kind}_*trial{k:02d}.wav"))
    assert len(hits) == 1, (d, kind, k)
    return hits[0]


def order(subject, cond):
    blocks = SINGLE if cond == "single_speaker" else COCKTAIL
    idx = list(range(len(blocks))) if subject in MALE_FIRST else [2, 3, 0, 1] + ([6, 7, 4, 5] if len(blocks) == 8 else [])
    n = 10 if cond == "single_speaker" else 6
    return [(blocks[b], k) for b in idx for k in range(n)]


def lagmat(X, lags):
    return np.concatenate([np.roll(X, l, 0) * (np.arange(len(X)) >= l)[:, None] for l in lags], 1)


res = []
N = 18 * FS
lags = range(0, 26)
for d in sorted(glob.glob(os.path.join(root, "subject_data", sys.argv[3] if len(sys.argv) > 3 else "R*"))):
    s = os.path.basename(d)
    for cond in ["single_speaker", "cocktail_party"]:
        e = mne.read_epochs(os.path.join(d, f"{s}_{cond}_meg-epo.fif"), preload=True)
        e.info["bads"] = sorted(set(e.info["bads"]))
        X = e.get_data(picks=mne.pick_types(e.info, meg="mag", exclude="bads"))
        X = resample_poly(X, 1, 2, axis=-1)
        X = sosfiltfilt(sos, X, axis=-1)[:, :, :N + 100]
        tr = order(s, cond)
        fgkind = "single" if cond == "single_speaker" else "fg"
        A = np.array([env(wav(b, fgkind, k)) for b, k in tr])
        B = None if cond == "single_speaker" else np.array([env(wav(b, "bg", k)) for b, k in tr])
        # PCA on all epochs
        Z = X.transpose(0, 2, 1).reshape(-1, X.shape[1])
        Z = (Z - Z.mean(0)) / Z.std(0)
        U, S, Vt = np.linalg.svd(Z[::5], full_matrices=False)
        P = (Z @ Vt[:40].T).reshape(len(X), -1, 40)
        L = np.array([lagmat(p, lags) for p in P])[:, :N]
        Y = A[:, :N]
        blk = np.array([b for b, _ in tr])
        Ar = np.array([A[j] - A[blk == blk[j]].mean(0) for j in range(len(tr))])  # trial-specific envelope part
        for i in range(len(tr)):
            tri = [j for j in range(len(tr)) if j != i]
            XX = L[tri].reshape(-1, L.shape[-1]); yy = Y[tri].reshape(-1)
            C = XX.T @ XX
            w = np.linalg.solve(C + np.trace(C) / len(C) * np.eye(len(C)), XX.T @ yy)
            full = np.array([lagmat(p, lags) for p in P[i:i + 1]])[0] @ w  # N+100 samples
            rec = full[:N]
            rs = np.array([np.corrcoef(rec, a[:N])[0, 1] for a in A])
            rr = np.array([np.corrcoef(rec, a[:N])[0, 1] for a in Ar])

            def sweep_of(a):
                v = []
                for sh in range(-50, 51):
                    seg = full[max(0, sh):max(0, sh) + N - 60]
                    ref = a[max(0, -sh):max(0, -sh) + N - 60]
                    m = min(len(seg), len(ref))
                    v.append(np.corrcoef(seg[:m], ref[:m])[0, 1])
                return v
            sweep, sweep_res = sweep_of(A[i]), sweep_of(Ar[i])
            r = dict(subject=s, cond=cond, epoch=i + 1, block=tr[i][0], trial=tr[i][1], r=float(rs[i]),
                     rank=int((rs > rs[i]).sum()), best_other=float(np.delete(rs, i).max()),
                     peak_lag_ms=int((np.argmax(sweep) - 50) * 10), sweep=[float(v) for v in sweep],
                     r_res=float(rr[i]), rank_res=int((rr > rr[i]).sum()), n_cand=len(tr),
                     peak_lag_res_ms=int((np.argmax(sweep_res) - 50) * 10), sweep_res=[float(v) for v in sweep_res])
            if B is not None:
                r["r_bg"] = float(np.corrcoef(rec, B[i][:N])[0, 1])
            res.append(r)
        sub = [r for r in res if r["subject"] == s and r["cond"] == cond]
        print(s, cond, "mean r %.3f" % np.mean([r["r"] for r in sub]), "rank0 %d/%d" % (sum(r["rank"] == 0 for r in sub), len(sub)),
              "median lag", np.median([r["peak_lag_ms"] for r in sub]),
              "res: rank0 %d, median rank %.0f, median lag %.0f" % (sum(r["rank_res"] == 0 for r in sub), np.median([r["rank_res"] for r in sub]), np.median([r["peak_lag_res_ms"] for r in sub])),
              "" if B is None else "r_bg %.3f" % np.mean([r["r_bg"] for r in sub]), flush=True)
json.dump(res, open(out, "w"))
