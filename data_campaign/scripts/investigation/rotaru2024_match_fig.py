"""Figure for the audio recovery (match_audio.json): A) shipped envelope vs SparrKULee podcast_24 envelope (10 s);
B) window offsets vs time for the 10 SparrKULee matches (constant); C) the same against rotaru2026's
silence-trimmed wavs (offset steps at trimmed pauses). Writes audio_match.png."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402  (puts the repository on sys.path)
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = f"{paths.R}/rotaru2024/"
m = json.load(open(R + "match_audio.json")); E = np.load(R + "shipped_env_bycond.npz")
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
n, p, off = "Heeft_het_zin_om_fair_trade_te_kopen_10min", "podcast_24", 18.0
e = E[n]; c = np.load(R + f"audio_env/sparr__{p}.npy")
t = np.arange(200 * 128, 210 * 128); z = lambda x: (x - x.mean()) / x.std()
ax[0].plot(t / 128, z(e[t]), label="shipped envelope"); ax[0].plot(t / 128, z(c[t + int(off * 128)]), label=f"SparrKULee {p} from {off} s")
ax[0].set_xlabel("trial time (s)"); ax[0].legend(fontsize=8); ax[0].set_title("A: one podcast, 10 s")
for k, v in m.items():
    for cn, x in v.items():
        if cn.startswith("sparr"):
            ax[1].plot(x["t"], (np.array(x["offset_s"]) - x["offset0_s"]) * 1e3, ".-", label=f"{cn[7:]}: {x['offset0_s']:.4f} s")
        elif cn.startswith("r2026") and isinstance(x, dict):
            o = np.array(x["offset_s"]); r = np.array(x["r"])
            ax[2].plot(np.array(x["t"])[r > 0.8], o[r > 0.8], ".-", lw=0.7)
ax[1].set_ylim(-5, 5); ax[1].set_xlabel("trial time (s)"); ax[1].set_ylabel("offset - constant (ms)")
ax[1].legend(fontsize=6, ncol=2); ax[1].set_title("B: 10 SparrKULee matches (10-s windows, r > 0.8)")
ax[2].set_xlabel("trial time (s)"); ax[2].set_ylabel("position in rotaru2026 wav - trial time (s)")
ax[2].set_title("C: rotaru2026 silence-trimmed wavs (no constant offset)")
fig.tight_layout(); fig.savefig(R + "audio_match.png", dpi=120)
