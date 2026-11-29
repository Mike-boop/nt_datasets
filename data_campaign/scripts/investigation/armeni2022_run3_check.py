"""armeni2022: the recovered run 3 of sub-003 ses-008 and its TextGrids, checked on a standardised copy.

usage: armeni2022_run3_check.py [standardised] [out]   (defaults R/armeni2022/standardised, R/armeni2022/investigation)

Per story trial of sub-003 ses-008 and sub-001 ses-008 (reference, shipped onsets):
1. UADC003 (the recorded sound, already drift-corrected and at 1000 Hz) vs the trial's wav: 2-40 Hz envelope lag
   within +-1 s (> 0: sound after the trial onset), its r, and a Theil-Sen line through 10-s windows of the
   70-250 Hz waveform (onset_ms, residual drift_ppm). For sub-003 run 3 also the envelope r against every wav.
2. TextGrid check: ratio of the mean UADC003 envelope inside vs outside the TextGrid's words, for the word tier
   shifted by -3..+3 s (peak at 0 s = the words match the sound as recorded).
Writes run3_check.csv, run3_words.npz and a two-panel figure.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paths import R  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import butter, correlate, hilbert, resample_poly, sosfiltfilt  # noqa: E402
from scipy.stats import theilslopes  # noqa: E402

from cnsp_datasets.standardise.iohelpers import read_wav  # noqa: E402

FS = 1000
HF = butter(4, [70, 250], "bandpass", fs=FS, output="sos")
LF = butter(4, [2, 40], "bandpass", fs=FS, output="sos")
SHIFTS = np.arange(-3000, 3001, 10)  # ms


def peak(sig, ref, lo, hi):
    """Lag (samples, from lo) and r of the best match of ref inside sig[lo:hi + len(ref)]."""
    lo = max(lo, 0)
    seg = sig[lo:hi + len(ref)]
    c = correlate(seg, ref, "valid", method="fft")
    k = int(np.argmax(np.abs(c)))
    r = c[k] / np.sqrt(np.sum(ref ** 2) * np.sum(seg[k:k + len(ref)] ** 2) + 1e-30)
    return lo + k, float(r)


def words(path):
    """(xmin, xmax) of the non-empty, non-'sp' intervals of the first tier of a long-format TextGrid."""
    tier = open(path).read().split("item [2]")[0]
    iv = re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "(.*)"', tier)
    return [(float(a), float(b)) for a, b, t in iv if t.strip() not in ("", "sp")]


def wav(std, name):
    x, fs = read_wav(f"{std}/stimuli/audio/{name}.wav")
    return resample_poly(x.mean(0).astype(float), FS, int(fs))


def main(std, out):
    out.mkdir(parents=True, exist_ok=True)
    rows, curves, env3 = [], {}, None
    for sub in (3, 1):
        d = std / f"sub-{sub:03d}" / "ses-008" / "meg"
        for ev in sorted(d.glob("*_events.tsv")):
            e = pd.read_csv(ev, sep="\t").iloc[0]
            if not re.fullmatch(r"\d\d_\d", str(e.stim_name)):
                continue
            raw = mne.io.read_raw_fif(str(ev).replace("_events.tsv", "_meg.fif"), verbose="ERROR")
            a = raw.get_data(picks=[c for c in raw.ch_names if c.startswith("UADC003")])[0]
            ah, ae = sosfiltfilt(HF, a), sosfiltfilt(LF, np.abs(hilbert(a)))
            s = wav(std, e.stim_name)
            sh, se = sosfiltfilt(HF, s), sosfiltfilt(LF, np.abs(hilbert(s)))
            n = min(len(s), len(a) - 2 * FS)
            le, re_ = peak(np.r_[np.zeros(FS), ae], se[:n], 0, 2 * FS)
            le -= FS
            tt, ll = [], []
            for w in range(0, n - 10 * FS, 5 * FS):
                p, r = peak(ah, sh[w:w + 10 * FS], le + w - 30, le + w + 30)
                if abs(r) >= 0.1:
                    tt.append((w + 5 * FS) / FS)
                    ll.append(1e3 * (p - w) / FS)
            slope, icpt = theilslopes(ll, tt)[:2] if len(tt) >= 5 else (np.nan, np.nan)
            # words inside vs outside, shifted
            env = np.abs(hilbert(sosfiltfilt(LF, a)))
            mask = np.zeros(len(env), bool)
            for a0, b0 in words(f"{std}/{e.stim_feature_textgrid_file}"):
                mask[int(a0 * FS):int(b0 * FS)] = True
            ratio = []
            for sft in SHIFTS:
                m = np.roll(mask, sft)
                ratio.append(env[m].mean() / env[~m].mean())
            curves[f"sub{sub}_{e.stim_name}"] = np.array(ratio)
            run = ev.name.split("run-")[1][:3]
            rows.append(dict(sub=sub, run=run, wav=e.stim_name, dur_s=len(a) / FS, lag_env_ms=1e3 * le / FS,
                             r_env=re_, n_windows=len(tt), onset_ms=icpt, drift_ppm=slope * 1e3,
                             words_peak_ms=int(SHIFTS[int(np.argmax(ratio))]), words_ratio0=ratio[len(SHIFTS) // 2]))
            print(rows[-1], flush=True)
            if sub == 3 and e.stim_name.endswith("_3"):
                env3 = ae
    # run 3 of sub-003 against every session-8 wav (envelope r at the best lag within +-2 s, first 120 s)
    cross = {}
    for k in sorted(c for c in curves if c.startswith("sub3_")):
        name = k.split("_", 1)[1]
        se = sosfiltfilt(LF, np.abs(hilbert(wav(std, name))))[:120 * FS]
        cross[name] = peak(np.r_[np.zeros(2 * FS), env3], se, 0, 4 * FS)[1]
    df = pd.DataFrame(rows)
    df["r_run3_audio_vs_wav"] = [cross.get(w) if s == 3 else np.nan for s, w in zip(df["sub"], df.wav)]
    df.to_csv(out / "run3_check.csv", index=False)
    np.savez(out / "run3_words.npz", shifts_ms=SHIFTS, **curves)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, c in curves.items():
        is3 = k == "sub3_08_3"
        ax[0].plot(SHIFTS / 1e3, c, color="C3" if is3 else ("C0" if k.startswith("sub3") else "0.7"),
                   lw=2 if is3 else 0.8, label="sub-003 run 3 (restart)" if is3 else None, zorder=3 if is3 else 1)
    ax[0].plot([], [], color="C0", lw=0.8, label="sub-003 other parts")
    ax[0].plot([], [], color="0.7", lw=0.8, label="sub-001 ses-008")
    ax[0].set(xlabel="TextGrid shift (s)", ylabel="UADC003 envelope in words / outside",
              title="TextGrid words vs recorded sound")
    ax[0].legend(fontsize=8)
    names = sorted(cross)
    ax[1].bar(range(len(names)), [cross[n] for n in names], color=["C3" if n.endswith("_3") else "C0" for n in names])
    ax[1].set_xticks(range(len(names)), names)
    ax[1].set(ylabel="envelope r (best lag, first 120 s)", title="sub-003 ses-008 run-3 UADC003 vs each wav")
    fig.tight_layout()
    fig.savefig(out / "run3_check.png", dpi=110)


if __name__ == "__main__":
    std = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "armeni2022" / "standardised"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else R / "armeni2022" / "investigation"
    main(std, out)
