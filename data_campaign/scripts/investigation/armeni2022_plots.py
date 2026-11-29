"""armeni2022: report figures from saved outputs (no MEG read).

usage: armeni2022_plots.py [out_dir]   (default R/armeni2022/investigation)
audio_lag.png: UADC003 vs the shipped wav_onset per story part (R/armeni2022/audio_lag.csv, from
armeni2022_audio_lag.py): onset and drift histograms, onset per session.
hf_trf.png: 30-60 and 30-250 Hz TRF GFP per participant from the run-2 validation (validation_trfs.npz),
normalised by the median GFP in the noise window (-75..-20 ms): the spike at ~0 ms is the stimulus artefact.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paths import R  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = R / "armeni2022"


def audio_lag(out):
    d = pd.read_csv(D / "audio_lag.csv")
    d = d[(d.code < 100) & d.onset_ms.notna()]
    d["sub"] = d.file.str[4:7].astype(int)
    d["ses"] = d.file.str[-3:].astype(int)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].hist(d.onset_ms, bins=np.arange(-3.5, 3.6, 0.25), color="0.5")
    ax[0].set(xlabel="sound onset - shipped wav_onset (ms)", ylabel="story parts",
              title=f"onset: {d.onset_ms.mean():+.1f} +- {d.onset_ms.std():.1f} ms (n {len(d)})")
    ax[1].hist(d.drift_ppm, bins=30, color="0.5")
    ax[1].set(xlabel="drift (ppm, MEG clock vs audio)",
              title=f"drift: {d.drift_ppm.mean():+.2f} +- {d.drift_ppm.std():.2f} ppm")
    for s, g in d.groupby("sub"):
        ax[2].plot(g.ses + (s - 2) * 0.15, g.onset_ms, "o", ms=3, label=f"sub-00{s}")
    ax[2].set(xlabel="session", ylabel="onset (ms)", title="per part (sub-003 ses-001 part 1 skipped)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "audio_lag.png", dpi=110)


def hf_trf(out):
    z = np.load(D / "run2" / "validation" / "validation_trfs.npz")
    subs = sorted({k.split("/")[0] for k in z.files})
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for a, tier, band in ((ax[0], "mlr", "30-60 Hz"), (ax[1], "brainstem", "30-250 Hz")):
        for s in subs:
            lags = 1e3 * z[f"{s}/{tier}_lags_s"]
            gfp = z[f"{s}/{tier}"].std(0)
            gfp /= np.median(gfp[(lags >= -75) & (lags <= -20)])
            a.plot(lags, gfp, lw=1, label=f"sub-00{s}")
        a.axvline(0, color="k", lw=0.5)
        a.axvspan(-75, -20, color="0.9", zorder=0)
        a.set(xlabel="lag (ms)", title=f"{band} TRF GFP (run-2 validation, sessions 1-3)")
    ax[0].set_ylabel("GFP / median noise-window GFP")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "hf_trf.png", dpi=110)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else D / "investigation"
    out.mkdir(parents=True, exist_ok=True)
    audio_lag(out)
    hf_trf(out)
