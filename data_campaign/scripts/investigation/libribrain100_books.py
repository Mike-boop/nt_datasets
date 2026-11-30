"""
libribrain100 run 2: combine the per-book validations of subject 0 (validation_book_<book>/, one run per book with
--conditions) and the sessions 11-12 run (subjects 1-32 + subject 0's last two Sherlock1 sessions) into one figure:
coherence spectrum per book minus its null median (the |coherency| bias depends on how much data a unit has), subject 0's complex coherency pooled over books (weighted by sessions), and low-tier r per book.
Books without a validation.json (still running, killed) or without audio (no coherence) are listed, not plotted.
usage: python -I libribrain100_books.py <run2 dir> <out.png>
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BOOKS = ["sherlock1", "sherlock2", "sherlock3", "sherlock4", "sherlock5", "sherlock6", "sherlock7", "sherlock8",
         "sherlock9", "themoth", "timit", "mochatimit"]


def load(run):
    """(spectrum dict, low summary, n trials scored) of one validation folder, or None if not usable."""
    f = run / "validation.json"
    if not f.exists():
        return None
    s = json.loads(f.read_text())
    m = s["summary"]
    if "coherence" not in m:
        return None
    n = sum(1 for sub in s["subjects"] for t in sub["trials"] if "error" not in t)
    return m["coherence"]["spectrum"], m.get("low", {}), n


def main(run2, out):
    run2 = Path(run2)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw=dict(width_ratios=[2.2, 1]))
    cmap = plt.get_cmap("tab20")
    pooled, weights, rows, missing = None, 0, [], []
    for i, b in enumerate(BOOKS):
        got = load(run2 / f"validation_book_{b}")
        if got is None:
            missing.append(b)
            continue
        sp, low, n = got
        f = np.array(sp["freqs"])
        coh = np.array(sp["mean"]["coh"]) - np.array(sp["mean"]["null_50"])  # bias: null median
        ax.plot(f, coh, color=cmap(i), lw=1, label=f"{b} ({n} sess.)")
        z = np.load(run2 / f"validation_book_{b}" / "validation_trfs.npz")
        c, ch = z["0/coherence"], list(z["0/channels"])  # complex pooled coherency, freqs x channels
        if pooled is None:
            pooled, chans, bias2 = np.zeros_like(c), ch, np.zeros(len(f))
        if ch != chans:
            raise ValueError(f"{b}: channels differ from the first book")
        pooled += n * c
        bias2 += (n * np.array(sp["mean"]["null_50"])) ** 2  # random-phase null: magnitudes add in quadrature
        weights += n
        rows.append((b, low.get("median_r", np.nan), n))
    if pooled is not None:
        # complex average over books per channel (same subject, same sensors), then |.|, then mean over channels;
        # its null median is approximated by the books' null medians added in quadrature (random phase)
        comp = np.abs(pooled / weights).mean(-1) - np.sqrt(bias2) / weights
        ax.plot(f, comp, color="k", lw=2, label=f"subject 0, complex pool over books ({weights} sessions)")
        m0 = load(run2 / f"validation_book_{rows[0][0]}")[0]["mean"]
        ax.plot(f, np.array(m0["null_95"]) - np.array(m0["null_50"]), color="0.5", ls="--", lw=1,
                label=f"null 95% - median ({rows[0][0]})")
        ax.axhline(0, color="0.7", lw=0.6)
    ses = load(run2 / "validation_ses11-12")
    if ses is not None:
        sp, low, n = ses
        ax.plot(sp["freqs"], np.array(sp["mean"]["coh"]) - np.array(sp["mean"]["null_50"]), color="#c0392b", lw=2, ls=":",
                label=f"sessions 11-12 (subjects 1-32 + sub-0; {n} trials)")
        rows.append(("ses 11-12 (33 subj)", low.get("median_r", np.nan), n))
    ax.set_xlim(0, 16)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("|coherency| - null median (mean over channels)")
    ax.set_title("libribrain100 run 2: envelope-MEG coherence per book (subject 0)", fontsize=10)
    ax.legend(fontsize=7, ncol=2, frameon=False)
    names = [r[0] for r in rows]
    ax2.barh(range(len(rows)), [r[1] for r in rows], color=[cmap(BOOKS.index(n)) if n in BOOKS else "#c0392b"
                                                           for n in names])
    ax2.set_yticks(range(len(rows)), [f"{r[0]} ({r[2]})" for r in rows], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("low-tier r (0.5-8 Hz, held out)")
    ax2.set_title("low tier per unit" + (f"\nnot yet / no audio: {', '.join(missing)}" if missing else ""), fontsize=9)
    for a in (ax, ax2):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("plotted:", [r[0] for r in rows], "missing:", missing)


if __name__ == "__main__":
    main(*sys.argv[1:3])


def units(run2):
    """(complex coherency freqs x channels, weight in s, null median spectrum, freqs, channels) per unit: each book of
    subject 0 and each subject of the sessions 11-12 run; weight = summed duration of its scored trials."""
    out = []
    folders = [run2 / f"validation_book_{b}" for b in BOOKS] + [run2 / "validation_ses11-12"]
    for d in folders:
        if not (d / "validation.json").exists():
            continue
        s = json.loads((d / "validation.json").read_text())
        if "coherence" not in s["summary"]:
            continue
        null = np.array(s["summary"]["coherence"]["spectrum"]["mean"]["null_50"])
        z = np.load(d / "validation_trfs.npz")
        for sub in s["subjects"]:
            key = f"{list(s['subjects']).index(sub)}" if f"{sub['subject']}/coherence" not in z.files else str(sub["subject"])
            if f"{key}/coherence" not in z.files:
                continue
            dur = sum(t.get("neural_s", 0) for t in sub["trials"] if "error" not in t)
            out.append((z[f"{key}/coherence"], dur, null, z[f"{key}/coherence_freqs"], list(z[f"{key}/channels"])))
    return out


def overall(run2, out_png):
    """All data: complex coherency averaged over every unit, weighted by listening duration; one curve and its null."""
    us = units(Path(run2))
    chans = us[0][4]
    if any(u[4] != chans for u in us):
        raise ValueError("units differ in channels")
    w = np.array([u[1] for u in us])
    pooled = sum(u[0] * d for u, d in zip(us, w)) / w.sum()
    bias = np.sqrt(sum((d * u[2]) ** 2 for u, d in zip(us, w))) / w.sum()
    f = us[0][3]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(f, np.abs(pooled).mean(-1), color="k", lw=2, label="|complex pool|, mean over channels")
    ax.plot(f, bias, color="0.5", ls="--", lw=1, label="null median (units in quadrature)")
    ax.set_xlim(0, 16)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("|coherency|")
    ax.set_title(f"libribrain100 run 2: envelope-MEG coherence, all data ({w.sum() / 3600:.1f} h, {len(us)} units, "
                 "weighted by duration)", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    print(f"{len(us)} units, {w.sum() / 3600:.1f} h")
