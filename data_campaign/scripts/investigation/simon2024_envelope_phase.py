"""simon2024: causal envelope filter (group delay, impulse response) and the run-2 TRFs with the shipped vs the
zero-phase envelope (grand GFP, per condition, per-subject peak latency); one figure.

usage: simon2024_envelope_phase.py OUT_PNG
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import butter, sosfilt, sosfreqz  # noqa: E402

FS = 128
RUN2 = paths.R / "simon2024" / "run2"
SOS = butter(5, [0.5, 8], "bandpass", fs=FS, output="sos")  # MATLAB designfilt bandpassiir order 10


def gfp(npz):
    """Per-subject GFP of the 0.5-8 Hz TRF (std over channels), lags in s."""
    z = np.load(npz)
    subs = sorted({k.split("/")[0] for k in z.files}, key=int)
    return z[f"{subs[0]}/low_lags_s"], np.array([z[f"{s}/low"].std(0) for s in subs])


def mm(v):
    """Scale to 0..0.85 (min-max) for stacked curves."""
    return 0.85 * (v - v.min()) / (v.max() - v.min())


def peak_ms(lags, g, lo=-0.15):
    """Lag of the GFP maximum from lo on, in ms."""
    m = lags >= lo
    return 1e3 * lags[m][np.argmax(g[m])]


w, h = sosfreqz(SOS, worN=2 ** 16, fs=FS)
gd = -np.gradient(np.unwrap(np.angle(h)), 2 * np.pi * w)
f = np.array([1, 2, 3, 4, 6, 8])
print("group delay ms", dict(zip(f.tolist(), np.round(1e3 * np.interp(f, w, gd)).tolist())))
x = np.zeros(FS * 8)
x[FS * 4] = 1
imp = sosfilt(SOS, x)  # shipped: causal
imp0 = sosfilt(SOS, imp[::-1])[::-1]  # adaptor zero_phase: the same filter run backwards on the shipped envelope
t = np.arange(len(x)) / FS - 4
print("impulse-response peak ms: causal", 1e3 * t[np.argmax(np.abs(imp))],
      "zero-phase", 1e3 * t[np.argmax(np.abs(imp0))])

fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
a = ax[0, 0]
m = (w > 0.3) & (w < 12)
a.plot(w[m], 1e3 * gd[m], "k")
a.set(xlabel="frequency (Hz)", ylabel="group delay (ms)", ylim=(0, 600),
      title="A. shipped envelope filter: causal Butterworth 0.5-8 Hz")
for fi in [2, 4]:
    a.annotate(f"{1e3 * np.interp(fi, w, gd):.0f} ms", (fi, 1e3 * np.interp(fi, w, gd)), textcoords="offset points",
               xytext=(5, 10))
a = ax[0, 1]
m = (t > -1) & (t < 1.5)
a.plot(t[m], imp[m] / np.abs(imp).max(), "C3", label="causal (shipped)")
a.plot(t[m], imp0[m] / np.abs(imp0).max(), "C0", label="causal + backward (zero_phase)")
a.axvline(0, color="k", lw=0.5)
a.set(xlabel="time (s)", ylabel="impulse response (norm.)", title="B. impulse response of the envelope filter")
a.legend(fontsize=8)

res = {}
for name, d, col in [("shipped", "validation", "C3"), ("zero-phase", "validation_zero_phase", "C0")]:
    lags, g = gfp(RUN2 / d / "validation_trfs.npz")
    res[name] = (lags, g)
    ax[1, 0].plot(1e3 * lags, g.mean(0) / g.mean(0).max(), col, label=f"{name} (18 subjects)")
pk = {n: np.array([peak_ms(lg, gs) for gs in gg]) for n, (lg, gg) in res.items()}
dpk = pk["zero-phase"] - pk["shipped"]
print("per-subject GFP peak ms: shipped median", np.median(pk["shipped"]), "zero-phase median",
      np.median(pk["zero-phase"]), "difference median", np.median(dpk), "IQR", np.percentile(dpk, [25, 75]))
ax[1, 0].axvline(0, color="k", lw=0.5)
ax[1, 0].set(xlabel="lag (ms)", ylabel="GFP (norm.)", title="C. 0.5-8 Hz TRF GFP, all trials (run 2)")
ax[1, 0].legend()
a = ax[1, 1]
for i, c in enumerate(["MC", "MD", "MF", "SD", "SF"]):
    lags, g = gfp(RUN2 / "validation" / f"cond_{c}" / "validation_trfs.npz")
    a.plot(1e3 * lags, mm(g.mean(0)) + i, "C3", lw=1)
    a.text(510, i + 0.3, c, fontsize=8)
for j, c in enumerate(["music", "speech"]):
    lags, g = gfp(RUN2 / "validation_zero_phase" / c / "validation_trfs.npz")
    a.plot(1e3 * lags, mm(g.mean(0)) + 5 + j, "C0", lw=1)
    a.text(510, 5 + j + 0.3, c, fontsize=8)
a.axvline(0, color="k", lw=0.5)
a.set(xlabel="lag (ms)", yticks=[], xlim=(-150, 560),
      title="D. per condition: shipped (red, MC..SF), zero-phase (blue)")
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=110)
