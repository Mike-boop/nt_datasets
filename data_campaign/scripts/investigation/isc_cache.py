"""
Preprocess standardised EEG trials for the stimulus-free alignment check (isc_alignment.py): pick channels,
0.5-40 Hz, interpolate bads, average reference, resample (isc_alignment.prepare); one npz per trial
(resumable).

The trial key groups trials that heard the same sound: `stimuli` = the trial's stimulus names joined by '+',
`provenance:<field>` = a provenance field (e.g. straetmans2021's `narrative`, which has no stimulus files).

usage: python -I isc_cache.py <standardised root> <cache dir> --key stimuli|provenance:<field>
       [--channels Fp1,Fp2,...] [--fs 100] [--match REGEX]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the checkout this script is in
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cnsp_datasets.reader import load_neural  # noqa: E402
from isc_alignment import prepare  # noqa: E402


def trial_key(vhdr: Path, side: dict, key: str) -> str:
    """The sound a trial heard (see module docstring); side = the trial's _eeg.json."""
    if key == "stimuli":
        ev = pd.read_csv(str(vhdr).replace("_eeg.vhdr", "_events.tsv"), sep="\t")
        return "+".join(sorted(ev.stim_name[ev.trial_type == "stimulus"].astype(str)))
    return str(side["Provenance"][key.split(":", 1)[1]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--key", required=True)
    ap.add_argument("--channels", default="")
    ap.add_argument("--fs", type=float, default=100.0)
    ap.add_argument("--match", default="", help="keep trials whose key matches this regex")
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    channels = a.channels.split(",") if a.channels else None
    for vhdr in sorted(a.root.glob("sub-*/ses-*/eeg/*_eeg.vhdr")):
        out = a.cache / vhdr.name.replace("_eeg.vhdr", ".npz")
        if out.exists():
            continue
        side = json.loads(Path(str(vhdr).replace(".vhdr", ".json")).read_text())
        key = trial_key(vhdr, side, a.key)
        if not re.search(a.match, key):
            continue
        raw = load_neural(vhdr, preload=True).pick("eeg")
        if channels:
            raw.pick([c for c in channels if c in raw.ch_names])  # isc_alignment uses the channels common to all
        x, fs, names = prepare(raw, fs=a.fs)
        np.savez(out, data=x, ch_names=np.array(names), fs=fs, subject=vhdr.name.split("_")[0], key=key,
                 condition=side.get("CnspCondition", ""))
        print(out.name, key, x.shape[1], flush=True)


if __name__ == "__main__":
    main()
