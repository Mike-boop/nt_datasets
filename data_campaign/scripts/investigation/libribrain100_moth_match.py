"""LibriBrain2 TheMoth word times (timepodcast) vs ds003020 TextGrid word times, per story: offset and scale."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import glob, os, re
import numpy as np
import pandas as pd
from scipy.io import wavfile

LB = str(paths.R / "libribrain100/download/LibriBrain2/TheMoth/derivatives/events")
DS = str(paths.R / "libribrain100/moth_ds003020")


def textgrid_words(path):
    """(xmin, text) of the non-empty intervals of the word tier of a long-format Praat TextGrid."""
    txt = open(path, encoding="utf-8", errors="replace").read()
    tiers = re.split(r'item \[\d+\]:', txt)[1:]
    tier = next(t for t in tiers if re.search(r'name = "(word|words)"', t))
    iv = re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "(.*?)"', tier, flags=re.S)
    return [(float(a), w.strip().lower()) for a, b, w in iv if w.strip() and w.strip().lower() not in ("sp", "{lg}", "{ns}", "sil")]


rows = []
for f in sorted(glob.glob(f"{LB}/*_events.tsv")):
    e = pd.read_csv(f, sep="\t")
    w = e[e.kind == "word"]
    story = w.wavile.iloc[0].split("/")[1]
    lb = list(zip(w.timepodcast.values, w.segment.astype(str).str.lower().str.strip(".,!?;:\"'").values))
    tg = textgrid_words(f"{DS}/derivatives/TextGrids/{story}.TextGrid")
    fs, x = wavfile.read(f"{DS}/stimuli/{story}.wav", mmap=True)
    # greedy match of identical word sequences: index words by text, pair in order
    j, pairs = 0, []
    for t, word in lb:
        for k in range(j, min(j + 20, len(tg))):
            if tg[k][1].strip(".,!?;:\"'") == word:
                pairs.append((t, tg[k][0]))
                j = k + 1
                break
    p = np.array(pairs)
    slope, icpt = np.polyfit(p[:, 0], p[:, 1], 1)
    res = p[:, 1] - (slope * p[:, 0] + icpt)
    d = p[:, 1] - p[:, 0]
    rows.append(dict(story=story, session=os.path.basename(f).split("_")[1], n_lb=len(lb), n_tg=len(tg), n_pair=len(p),
                     offset_med_ms=1e3 * np.median(d), offset_iqr_ms=1e3 * np.subtract(*np.percentile(d, [75, 25])),
                     scale_ppm=(slope - 1) * 1e6, resid_mad_ms=1e3 * np.median(np.abs(res)),
                     wav_fs=fs, wav_s=len(x) / fs, lb_end_s=float((w.timepodcast + w.duration).max())))
d = pd.DataFrame(rows)
d.to_csv(str(paths.R / "libribrain100/moth_match.csv"), index=False, float_format="%.3f")
print(d.round(2).to_string())
