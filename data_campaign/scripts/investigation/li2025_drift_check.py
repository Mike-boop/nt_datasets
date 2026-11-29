"""
li2025 drift check: per-part template-match delays on the drift-corrected data (adaptor, onset="none",
drift_ppm=DRIFT_PPM), same preprocessing/fits/matching as alignment/common.py + subject_delays.estimate; slope of
the part delays relative to the whole-recording delay vs v5 (uncorrected) part_delays.json.
usage: li2025_drift_check.py <download> <trf_weights> <v5 part_delays.json> <out json> [subjects,comma]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository
import mne  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import resample_poly, sosfiltfilt  # noqa: E402
from scipy.stats import theilslopes  # noqa: E402

from cnsp_datasets.datasets.li2025.adaptor import DRIFT_PPM, Li2025Adaptor  # noqa: E402
from cnsp_datasets.datasets.li2025.alignment.common import (FS, MATCH_LAGS, N, N_PARTS, SOS, WIN, design,  # noqa: E402
                                                             envelope, load_weights, regularised)
from cnsp_datasets.datasets.li2025.alignment.subject_delays import estimate  # noqa: E402

src, weights, v5, out = sys.argv[1:5]
before = {int(k): v for k, v in json.load(open(v5)).items()}
subs = [int(s) for s in sys.argv[5].split(",")] if len(sys.argv) > 5 else [s for s, v in before.items()
                                                                          if not v["fallback"]]
_, common, stack = load_weights(weights)
template = stack("A", "w_corrected").mean(0)[WIN].ravel()
env = envelope(src)
res = {}
for rec in Li2025Adaptor(src, onset="none", drift_ppm=DRIFT_PPM).parse():
    if rec.subject not in subs:
        continue
    raw = rec.neural_data_fn()
    raw.pick("mag", exclude=raw.info["bads"] + ["MEG062"])
    raw.add_proj(mne.preprocessing.compute_proj_hfc(raw.info, order=1, verbose="ERROR"))
    raw.apply_proj(verbose="ERROR")
    raw.filter(0.1, None, verbose="ERROR")
    Y = sosfiltfilt(SOS, resample_poly(raw.get_data(), FS, 1000, axis=1), axis=1)[:, :N].T
    Y = ((Y - Y.mean(0)) / Y.std(0))[:, [raw.ch_names.index(c) for c in common]]
    X = design(env[:len(Y)], MATCH_LAGS)
    idx = np.array_split(np.arange(len(Y)), N_PARTS if len(Y) == N else 2)
    w = [np.linalg.solve(regularised(X[i]), X[i].T @ Y[i]) for i in [slice(None)] + idx]
    e = estimate(template, w[0], np.array(w[1:]))
    t = np.array([i.mean() / FS for i in idx])
    b = before[rec.subject]
    res[rec.subject] = dict(delay_s=e["delay"], part_delays_s=e["part_delays"].tolist(), centres_s=t.tolist(),
                            delay_before_s=b["delay_s"], part_delays_before_s=b["part_delays_s"],
                            centres_before_s=b["centres_s"])
    print(rec.subject, round(e["delay"], 4), round(b["delay_s"], 4), flush=True)


def pooled(key_d, key_p, key_t):
    t = np.concatenate([v[key_t] for v in res.values()])
    d = np.concatenate([np.subtract(v[key_p], v[key_d]) for v in res.values()])
    return dict(theil_sen_ppm=float(theilslopes(d, t)[0] * 1e6), ols_ppm=float(np.polyfit(t, d, 1)[0] * 1e6))


summary = dict(drift_applied_ppm=DRIFT_PPM, n=len(res), before=pooled("delay_before_s", "part_delays_before_s",
                                                                       "centres_before_s"),
               after=pooled("delay_s", "part_delays_s", "centres_s"),
               per_subject={s: dict(before_ppm=float(np.polyfit(v["centres_before_s"], np.subtract(
                   v["part_delays_before_s"], v["delay_before_s"]), 1)[0] * 1e6), after_ppm=float(np.polyfit(
                   v["centres_s"], np.subtract(v["part_delays_s"], v["delay_s"]), 1)[0] * 1e6)) for s, v in res.items()})
print(json.dumps({k: v for k, v in summary.items() if k != "per_subject"}), json.dumps(summary["per_subject"]))
json.dump(dict(summary=summary, subjects=res), open(out, "w"), indent=1)
