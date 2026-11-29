"""Pause-robust audio search: cut envelopes into speech chunks between silences (pause truncation cannot split a
chunk) and locate each chunk >= 2.5 s in the fuglsang2018 streams by normalised cross-correlation (10 Hz, 64 Hz).
Positive control: 2018 wavs with pauses truncated to 450 ms, envelope by the README recipe.
Usage: fuglsang2020_match_chunks.py <match_dir> <wav_dir> <root> <fig> <sub> [...]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from pymatreader import read_mat
from fuglsang2020_match_audio import envelope, ncc
from fuglsang2020_match_audio_lf import lf, best, truncate_pauses

MIN_CHUNK, MIN_PAUSE = 160, 10  # 2.5 s, 0.15 s at 64 Hz


def chunks(e):
    """Speech chunks of the 64 Hz envelope e between pauses (below p5 + 15 % of the p5-p90 range)."""
    lo, hi = np.percentile(e, [5, 90])
    quiet = e < lo + 0.15 * (hi - lo)
    out, start, i = [], 0, 0
    while i < len(e):
        if quiet[i]:
            j = i
            while j < len(e) and quiet[j]:
                j += 1
            if j - i >= MIN_PAUSE:
                if i - start >= MIN_CHUNK:
                    out.append((start, i))
                start = j
            i = j
        else:
            i += 1
    if len(e) - start >= MIN_CHUNK:
        out.append((start, len(e)))
    return out


def match(e, st):
    return [best(e[a:b], st)[0] for a, b in chunks(e)]


if __name__ == "__main__":
    mdir, wav_dir, root, fig = sys.argv[1:5]
    st = {k: lf(v["env"]) for k, v in np.load(os.path.join(mdir, "streams2018.npy"), allow_pickle=True).item().items()}
    ctrl = []
    for f in ["aske_story1_trial_3.wav", "aske_story3_trial_5.wav", "marianne_story4_trial_10.wav",
              "marianne_story5_trial_7.wav"]:
        fs, x = wavfile.read(os.path.join(wav_dir, f))
        ctrl += match(lf(envelope(truncate_pauses(x[:, 0] if x.ndim == 2 else x, fs), fs)), st)
    print("CONTROL chunks", len(ctrl), "median r %.3f, p10 %.3f" % (np.median(ctrl), np.percentile(ctrl, 10)))
    idx = json.load(open(os.path.join(os.path.dirname(mdir.rstrip("/")), "envelope_index.json")))
    res = {}
    for sub in sys.argv[5:]:
        rs = []
        for r in [r for r in idx if r["sub"] == sub]:
            rs += match(lf(np.asarray(read_mat(os.path.join(root, r["file"]))["dat"]["feat"], float)), st)
        res[sub] = rs
        print(sub, "chunks", len(rs), "median r %.3f, p99 %.3f, max %.3f, n>0.95 %d"
              % (np.median(rs), np.percentile(rs, 99), max(rs), sum(v > 0.95 for v in rs)), flush=True)
    json.dump(dict(control=ctrl, **res), open(os.path.join(mdir, "chunks.json"), "w"))
    bins = np.linspace(0.3, 1, 71)
    plt.figure(figsize=(7, 4))
    plt.hist(ctrl, bins, density=True, alpha=.6, label="control: 2018 wav, pauses cut to 450 ms")
    plt.hist(np.concatenate(list(res.values())), bins, density=True, alpha=.6,
             label="fuglsang2020 shipped envelopes (%s)" % ", ".join(res))
    plt.xlabel("best normalised cross-correlation of a speech chunk (>= 2.5 s) with any fuglsang2018 story")
    plt.ylabel("density")
    plt.legend(fontsize=8)
    plt.title("fuglsang2020 audio recovery: no chunk matches the fuglsang2018 audio")
    plt.tight_layout()
    plt.savefig(fig, dpi=120)
