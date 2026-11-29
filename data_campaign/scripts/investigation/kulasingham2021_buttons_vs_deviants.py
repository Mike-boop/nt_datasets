"""Button presses (MISC 024/025 from survey.json) vs deviant trials (trials.csv) under the readme block order."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import csv, glob, io, json, os, sys
import numpy as np

root, survey = sys.argv[1], sys.argv[2]
MALE_FIRST = ["R2522", "R2566", "R2568", "R2571", "R2572", "R2574", "R2576", "R2579", "R2582", "R2584", "R2585", "R2588"]
SINGLE = ["01jamesMATH", "02jamesLANG", "03kateMATH", "04kateLANG"]
COCKTAIL = ["05kateLANG", "06kateMATH", "07jamesLANG", "08jamesMATH", "09kateLANG", "10kateMATH", "11jamesLANG", "12jamesMATH"]
dev = {}
for f in glob.glob(os.path.join(root, "stimuli", "*", "*", "trials.csv")):
    b = os.path.basename(os.path.dirname(f))
    rows = list(csv.DictReader(io.StringIO(open(f, newline="").read().replace("\r\n", "\n").replace("\r", "\n"))))
    n = 10 if b in SINGLE else 6
    d = np.zeros(n, int)
    for r in rows:
        d[int(r["trial"])] += int(r["deviant"])
    dev[b] = d
    print(b, "rows", len(rows), "cols", list(rows[0].keys()), "deviants per trial", d.tolist())


def order(s, cond):
    blocks = SINGLE if cond == "single_speaker" else COCKTAIL
    idx = list(range(len(blocks))) if s in MALE_FIRST else [2, 3, 0, 1] + ([6, 7, 4, 5] if len(blocks) == 8 else [])
    n = 10 if cond == "single_speaker" else 6
    return [(blocks[b], k) for b in idx for k in range(n)]


T = json.load(open(survey))["trials"]
tab = {}  # (deviant?, line) -> count of trials with a press
alt = {}
for t in T:
    for name, ordf in (("readme", order), ("swapped", lambda s, c: order("R2522" if s not in MALE_FIRST else "R2567", c))):
        b, k = ordf(t["subject"], t["cond"])[t["epoch"] - 1]
        isdev = dev[b][k] > 0
        for line in ("MISC 024", "MISC 025"):
            pressed = any(x > 17.9 for x in t["buttons"][line])
            key = (name, bool(isdev), line)
            tab.setdefault(key, [0, 0]); tab[key][0] += pressed; tab[key][1] += 1
for k in sorted(tab):
    print(k, "pressed %d / %d trials = %.2f" % (tab[k][0], tab[k][1], tab[k][0] / tab[k][1]))

# per subject: yes-rate on deviant vs non-deviant trials, readme vs swapped order
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
subs = sorted({t["subject"] for t in T})
out = {}
for name, ordf in (("readme", order), ("swapped", lambda s, c: order("R2522" if s not in MALE_FIRST else "R2567", c))):
    for s in subs:
        h = [[0, 0], [0, 0]]
        for t in T:
            if t["subject"] != s:
                continue
            b, k = ordf(s, t["cond"])[t["epoch"] - 1]
            yes = any(x > 17.9 for x in t["buttons"]["MISC 025"])
            h[int(dev[b][k] > 0)][0] += yes; h[int(dev[b][k] > 0)][1] += 1
        out[(name, s)] = (h[1][0] / h[1][1], h[0][0] / h[0][1])
for s in subs:
    print(s, "group", "M" if s in MALE_FIRST else "F", "yes on deviant %.2f non-deviant %.2f | swapped %.2f %.2f" % (*out[("readme", s)], *out[("swapped", s)]))
fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(subs))
ax.bar(x - 0.2, [out[("readme", s)][0] for s in subs], 0.4, label="deviant trials (8/subject)")
ax.bar(x + 0.2, [out[("readme", s)][1] for s in subs], 0.4, label="non-deviant trials (80/subject)")
ax.plot(x, [out[("swapped", s)][0] for s in subs], "kx", label="deviant, counterbalancing swapped")
ax.set_xticks(x); ax.set_xticklabels(subs, rotation=90); ax.set_ylabel("fraction with 'yes' press (MISC 025)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(sys.argv[3], dpi=110)
