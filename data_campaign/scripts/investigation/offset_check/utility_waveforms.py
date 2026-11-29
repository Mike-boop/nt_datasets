"""Fronto-central 1-15 Hz TRF waveforms (subject means) of selected datasets vs the eeg_hw template.

Usage: utility_waveforms.py  (writes phase_offsets/utility/waveforms.png)
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (../paths.py: the repository on sys.path, the scratch root paths.R)
from cnsp_datasets.validate import offset  # noqa: E402

U = paths.R / "phase_offsets" / "utility"
FC = ["Fz", "FCz", "Cz", "FC1", "FC2", "C1", "C2", "F1", "F2"]
SETS = [("das2019", None), ("peng2026", None), ("wang2025", None), ("jehn2025_ci", None), ("zhang2023", None),
        ("diliberto2023 adults", ("diliberto2023", lambda k: int(k) > 100)),
        ("diliberto2023 infants", ("diliberto2023", lambda k: int(k) < 100))]
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600", "#ec4647", "#008a17"]


def fc_curve(rec_or_tpl, grid):
    T = offset._on_grid(rec_or_tpl, FC, grid)
    T = T / np.sqrt(np.nanmean(offset._on_grid(rec_or_tpl, rec_or_tpl["channels"], grid) ** 2))
    return np.nanmean(T, 0)


def main():
    tpl = offset.load_templates()["eeg_hw"]["trf"]
    grid = np.arange(-0.2, 0.6, 0.002)
    res = json.loads((U / "results.json").read_text())
    pooled = {r["dataset"]: r["new_ms"] for r in res["rows"]}
    fig, axes = plt.subplots(len(SETS), 1, figsize=(7, 1.6 * len(SETS) + 0.6), sharex=True)
    t0 = fc_curve(tpl, grid)
    for ax, (name, sel), col in zip(axes, SETS, COLORS):
        d, f = sel if sel else (name, None)
        subs = json.loads((U / d / "validation.json").read_text())["subjects"]
        curves = [fc_curve(s["offset_trf"], grid) for s in subs
                  if (s.get("offset_trf") or {}).get("trf") and (f is None or f(str(s["subject"])))]
        m = np.nanmean(curves, 0)
        ax.plot(grid * 1e3, t0 / np.nanmax(np.abs(t0)), color="#191919", lw=1.2, label="eeg_hw template")
        ax.plot(grid * 1e3, m / np.nanmax(np.abs(m)), color=col, lw=2, label=f"{name} (n={len(curves)})")
        p = pooled.get(name)
        if p is not None:
            ax.axvline(p, color=col, lw=0.8, ls="--")
        ax.axhline(0, color="#cccccc", lw=0.6)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
        ax.set_yticks([])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xlabel("lag (ms); dashed = pooled 'trf' offset")
    fig.suptitle("Fronto-central mean of the 1-15 Hz TRF (subject mean, peak-normalised) vs template", fontsize=10)
    fig.tight_layout()
    fig.savefig(U / "waveforms.png", dpi=130)


if __name__ == "__main__":
    main()
