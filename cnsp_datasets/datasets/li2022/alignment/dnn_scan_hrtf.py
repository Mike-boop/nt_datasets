"""li2022 per-trial DNN lag scan (accou2023 match-mismatch classifier fs128_1020-64_broadband), after
R/scripts/zhang2023/dnn_scan.py. EEG: the 128 Hz cache (prep.py; S marker at index pre) -> RawArray with
standard_1020 positions -> spec.eeg_steps() (high-pass, spherical-spline interpolation to BioSemi-64, average
reference), z-scored over the sound part. Stimuli: clean wav channels (c0 left, c1 right) through spec.stim_steps()
(Hilbert envelope, 128 Hz), z-scored. 5 s windows, 1 s hop, inside the sound part. EEG window at time t after S is
scored against the stimulus window starting at t - d; d scanned over +-LAG_S.
Sign: d > 0 = the EEG matches the sound d seconds later than the S marker implies (sound started after S, or a
longer neural latency than in accou2023). Stimuli: attended, ignored, two mismatched wavs (null). Cache per trial.
HRTF variant (dnn_scan_hrtf.py): stimuli = clean attended talker, HRTF mix (mean of the two ear envelopes),
HRTF ear on the attended side, and the HRTF mix of another wav (null).
usage: dnn_scan_hrtf.py <extracted_dir> <cache_dir> <out_dir> [subjects]"""
import os
import sys
from pathlib import Path

import mne
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from cnsp_datasets.align.specs import load_classifier  # noqa: E402

EX, CACHE, OUT = sys.argv[1:4]
SUBJ = sys.argv[4].split(",") if len(sys.argv) > 4 else [f"S{k}" for k in range(1, 18)]
os.makedirs(OUT, exist_ok=True)
LAG_S, HOP = 2.0, 128
LABEL_DIR = [0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0]
CH = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T7', 'T8', 'P7', 'P8', 'Fz', 'Cz',
      'Pz', 'Oz', 'FC1', 'FC2', 'CP1', 'CP2', 'FC5', 'FC6', 'CP5', 'CP6', 'TP9', 'TP10', 'POz', 'F1', 'F2', 'C1', 'C2',
      'P1', 'P2', 'AF3', 'AF4', 'FC3', 'FC4', 'CP3', 'CP4', 'PO3', 'PO4', 'F5', 'F6', 'C5', 'C6', 'P5', 'P6', 'AF7',
      'AF8', 'FT7', 'FT8', 'TP7', 'TP8', 'PO7', 'PO8', 'FT9', 'FT10', 'Fpz', 'CPz', 'FCz']
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(4)
model, spec, _ = load_classifier(
    os.environ.get("CNSP_CLASSIFIER", str(REPO / "playground/accou2023/classifiers/fs128_1020-64_broadband.pt")), dev)
FS, SEG = spec.fs, round(spec.segment_length * spec.fs)
LAGS = np.arange(-round(LAG_S * FS), round(LAG_S * FS) + 1)


@torch.no_grad()
def tower(x, eeg):
    x = torch.as_tensor(x, dtype=torch.float32, device=dev)[None]
    if eeg:
        x = model.eeg_spatial_filter(x)
    for p in (model.eeg_projections if eeg else model.stimfeat_projections):
        x = model.activation(p(x))
    return x[0]


RF = 1 + 2 * sum(3 ** i for i in range(model.n_layers))
WIN = SEG - RF + 1
SF = {}


def prep(x, fs):
    d = {"fs": fs, "data": x[None]}
    for st in spec.stim_steps():
        d = st.run(d)
    return np.asarray(d["data"]).ravel()


def unf(e):
    return tower(((e - e.mean()) / e.std())[None], False).unfold(1, WIN, 1)


for k in range(1, 33):
    x, fs = sf.read(f"{EX}/clean/clean/Trail{k}.wav")
    h, _ = sf.read(f"{EX}/hrtf/Trail{k}.wav")
    eh = [prep(h[:, c], fs) for c in range(2)]
    for c in range(2):
        SF[(k, c)] = unf(prep(x[:, c], fs))
        SF[(k, f"ear{c}")] = unf(eh[c])
    SF[(k, "mix")] = unf((eh[0] + eh[1]) / 2)


@torch.no_grad()
def scan(Ew, t, Sunf):
    """Ew (W, f, WIN) EEG windows at sound times t (W,) -> scores (n_lags, W); stimulus onset t - d."""
    out = np.full((len(LAGS), len(t)), np.nan, np.float32)
    n = Sunf.shape[1]
    tt = torch.as_tensor(t, device=dev)
    for b in range(0, len(LAGS), 64):
        lg = torch.as_tensor(LAGS[b:b + 64], device=dev)
        idx = tt[None] - lg[:, None]
        ok = (idx >= 0) & (idx < n)
        s = F.normalize(Sunf[:, idx.clamp(0, n - 1)].permute(1, 2, 0, 3), dim=-1)
        sc = model.linear(torch.einsum("wfk,lwgk->lwfg", Ew, s).flatten(start_dim=2)).squeeze(-1)
        sc[~ok] = float("nan")
        out[b:b + 64] = sc.cpu().numpy()
    return out


for s in SUBJ:
    c = np.load(f"{CACHE}/{s}.npz")
    grpB = int(s[1:]) > 8
    trials = sorted(int(k[4:]) for k in c if k.startswith("eeg_"))
    for k in trials:
        path = f"{OUT}/{s}_w{k:02d}.npz"
        if os.path.exists(path):
            continue
        x, pre = c[f"eeg_{k}"].astype(np.float64), int(c[f"pre_{k}"])
        raw = mne.io.RawArray(x, mne.create_info(CH, 128.0, "eeg"), verbose="ERROR")
        raw.set_montage("standard_1020", verbose="ERROR")
        for st in spec.eeg_steps():
            raw = st.run(raw)
        e = raw.get_data()
        n = min(SF[(k, 0)].shape[1] + WIN - 1 + RF - 1, e.shape[1] - pre)
        seg = e[:, pre:pre + n]
        e = (e - seg.mean(1, keepdims=True)) / seg.std(1, keepdims=True)
        E = tower(e, True)
        t = np.arange(0, n - SEG + 1, HOP)
        Ew = F.normalize(torch.stack([E[:, pre + j:pre + j + WIN] for j in t]), dim=-1)
        side = LABEL_DIR[k - 1] ^ grpB
        rng = np.random.default_rng(1000 * int(s[1:]) + k)
        nulls = [int(v) for v in rng.choice([j for j in range(1, 33) if j != k], 2, replace=False)]
        res = dict(att=scan(Ew, t, SF[(k, side)]), mix=scan(Ew, t, SF[(k, "mix")]),
                   ear=scan(Ew, t, SF[(k, f"ear{side}")]), null0=scan(Ew, t, SF[(nulls[0], "mix")]))
        np.savez(path, lags=LAGS, t=t, nulls=nulls, **{a: b.astype(np.float16) for a, b in res.items()})
        cm = np.nanmean(res["att"], 1)
        print(s, k, "windows", len(t), "peak d %+.3f s" % (LAGS[np.nanargmax(cm)] / FS), flush=True)
print("=== done", flush=True)
