"""chen2023: evidence for code -> wav mapping and events.tsv completeness, from explore/events/*.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import glob, json, os, numpy as np, pandas as pd
from scipy.io import wavfile
R = str(paths.R / "chen2023")
dur = {}
for w in sorted(glob.glob(f"{R}/download/stimuli/*.wav")):
    fs, x = wavfile.read(w, mmap=True); dur[int(os.path.basename(w)[:2])] = len(x) / fs
rows, runs = [], []
for f in sorted(glob.glob(f"{R}/explore/events/*.json")):
    j = json.load(open(f)); ev = np.array(j["events"])
    runs.append(dict(run=os.path.basename(f)[:-5], n_stim=j["n_stim"], n_tsv=j["n_tsv_stim"], n_times=j["n_times"],
                     codes=[s["code"] for s in j["stims"]], tsv_dt_ms=[m[1] for m in j["tsv_match"]],
                     tsv_cond_ok=all(m[0] == m[2] for m in j["tsv_match"])))
    for s in j["stims"]:
        later = ev[(ev[:, 0] > s["sample"]) & (ev[:, 2] >= 8192) & (ev[:, 2] < 16384)]  # response button
        resp = (later[0, 0] - s["sample"]) / 1000 if len(later) else np.nan
        rows.append(dict(run=os.path.basename(f)[:-5], cond=s["condition"], stim=s["stim"], resp_s=resp,
                         end_s=(j["n_times"] - s["sample"]) / 1000))
t = pd.DataFrame(rows); r = pd.DataFrame(runs)
t["dur"] = t.stim.map(dur); t["rt"] = t.resp_s - t.dur
print("trials", len(t), "runs", len(r))
print("RT after wav end (s), correct mapping:", t.rt.describe().round(2).to_dict())
rng = np.random.default_rng(0)
for k in range(3):
    perm = dict(zip(range(1, 25), rng.permutation(range(1, 25))))
    rt = t.resp_s - t.stim.map(perm).map(dur)
    print("shuffled mapping", k, "RT<0 fraction", round((rt < 0).mean(), 2), "RT sd", round(rt.std(), 2))
print("trials with RT<0.2 s:", t[t.rt < 0.2][["run", "cond", "stim", "resp_s", "dur", "rt"]].to_string())
print("trials past the recording end:", t[t.end_s < t.dur + 0.016].to_string())
print("stims per subject x stim count:\n", t.assign(sub=t.run.str[:16]).groupby("sub").stim.agg(lambda s: (len(s), s.nunique(), len(s) - s.nunique())).to_string())
print("runs where tsv misses trials:\n", r[r.n_tsv != r.n_stim].to_string())
print("tsv - trigger onset (ms) values:", sorted(set(x for v in r.tsv_dt_ms for x in v)), "tsv conditions all match:", r.tsv_cond_ok.all())
t.to_csv(f"{R}/explore/trials.csv", index=False)
