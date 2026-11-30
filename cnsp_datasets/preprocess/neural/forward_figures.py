"""
Review figures of the template forward models (forward.py): sensors on the fsaverage scalp per montage, and
parcel leadfield topographies (auditory cortex and a few reference parcels).

    python -m cnsp_datasets.preprocess.neural.forward_figures <forward_out_dir> <figure_dir> [--topo NPZ ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import mne
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cnsp_datasets.preprocess.neural.forward import _load, fetch_templates  # noqa: E402

# fsaverage MRI (~MNI305) mm: the parcel with the nearest centroid is plotted
TARGETS = {"L auditory (Heschl)": (-46, -20, 8), "R auditory (Heschl)": (48, -18, 8),
           "L V1": (-8, -96, 2), "L motor hand": (-38, -24, 58)}
VIEWS = (("front", 0, 2), ("left", 1, 2), ("top", 0, 1))


def plot_sensors(npz: Path, png: Path, scalp: np.ndarray, title: str) -> None:
    """Sensor positions (head frame, after coregistration) over the fsaverage scalp, three views."""
    with np.load(npz) as z:
        pos, bads, names = z["sensor_pos"] * 1e3, set(z["bads"]), z["ch_names"]
        prov = json.loads(str(z["provenance"]))
    scalp = scalp[::7] * 1e3
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    for ax, (view, i, j) in zip(axes, VIEWS):
        if view == "left":
            sel = scalp[:, 0] < 0
            ax.scatter(-scalp[sel, i], scalp[sel, j], s=1, c="0.8")
            ax.scatter(-pos[:, i], pos[:, j], s=12, c=["r" if n in bads else "C0" for n in names])
        else:
            ax.scatter(scalp[:, i], scalp[:, j], s=1, c="0.8")
            ax.scatter(pos[:, i], pos[:, j], s=12, c=["r" if n in bads else "C0" for n in names])
        ax.set_title(view)
        ax.set_aspect("equal")
        ax.set_xlabel("mm")
    final = prov["coregistration"].get("final", {})
    fig.suptitle(f"{title}\n{prov['positions'].get('source')} {prov['positions'].get('montage') or ''}; "
                 f"{len(names)} sensors (bads red); coreg {json.dumps(final)[:110]}", fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)


def _topo_info(z) -> tuple[mne.Info, np.ndarray]:
    """An info (positions from sensor_pos) and the rows to plot: EEG, else magnetometers."""
    types = z["ch_types"]
    kind = "eeg" if "eeg" in types else "mag"
    rows = np.flatnonzero(types == kind)
    names = [str(n) for n in z["ch_names"][rows]]
    info = mne.create_info(names, 1000.0, kind)
    if kind == "eeg":
        info.set_montage(mne.channels.make_dig_montage(dict(zip(names, z["sensor_pos"][rows].astype(float))),
                                                       coord_frame="head"), verbose="ERROR")
    else:
        for ch, p in zip(info["chs"], z["sensor_pos"][rows]):
            ch["loc"][:3] = p
    return info, rows


def plot_parcels(npz: Path, png: Path, title: str, targets: dict = TARGETS) -> list:
    """Leadfield topographies of the parcels nearest to `targets` (EEG average-referenced; MEG magnetometers)."""
    with np.load(npz) as z:
        info, rows = _topo_info(z)
        lf = z["leadfield_avgref"] if "leadfield_avgref" in z else z["leadfield"]
        cent, names, frac = z["parcel_centroid_mm"], z["parcel_names"], z["flip_energy_frac"]
        picked = [int(np.argmin(np.linalg.norm(cent - np.array(t), axis=1))) for t in targets.values()]
        fig, axes = plt.subplots(1, len(picked), figsize=(3.2 * len(picked), 3.6))
        for ax, (label, j) in zip(axes, zip(targets, picked)):
            mne.viz.plot_topomap(lf[rows, j], info, axes=ax, show=False, contours=4, cmap="RdBu_r")
            ax.set_title(f"{label}\n{names[j]}\nflip-mean energy {frac[j]:.2f}", fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.savefig(png, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return [str(names[j]) for j in picked]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out_dir")
    p.add_argument("figure_dir")
    p.add_argument("--topo", nargs="*", default=[], help="npz files to plot parcel topographies of")
    p.add_argument("--all-meg", action="store_true", help="sensor figures of every MEG montage (default: first)")
    a = p.parse_args(argv)
    out, figs = Path(a.out_dir), Path(a.figure_dir)
    figs.mkdir(parents=True, exist_ok=True)
    tpl = _load(json.dumps(fetch_templates(out / "templates"), sort_keys=True))
    scalp = tpl["scalp_tree"].data
    for summary in sorted(out.glob("*/forward_summary.json")):
        s = json.loads(summary.read_text())
        n_meg = 0
        for m in s["montages"]:
            n_meg += m["kind"] == "meg"
            if m["kind"] == "meg" and n_meg > 1 and not a.all_meg:
                continue
            png = figs / f"sensors_{s['dataset']}_{m['montage']}.png"
            if not png.exists():
                plot_sensors(summary.parent / m["file"], png, scalp, f"{s['dataset']} {m['montage']}")
    for npz in map(Path, a.topo):
        plot_parcels(npz, figs / f"topo_{npz.parent.name}_{npz.stem}.png", f"{npz.parent.name} {npz.stem}")


if __name__ == "__main__":
    main()
