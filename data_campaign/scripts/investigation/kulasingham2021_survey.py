"""Survey all kulasingham2021 epoch files: counts, bads, dates, MISC pulses (end trigger, buttons), flat/loud channels.

The end pulse on MISC 014 is located at sub-sample resolution as the centroid of (5 V - x) over +-8 samples around the
minimum (the decimation low-pass spreads a ~ms TTL pulse over a few 200 Hz samples)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import glob, json, os, sys
import mne
import numpy as np

mne.set_log_level("ERROR")
root, out = sys.argv[1], sys.argv[2]
rows, trials = [], []
for d in sorted(glob.glob(os.path.join(root, "subject_data", "R*"))):
    s = os.path.basename(d)
    for k in ["single_speaker", "cocktail_party"]:
        e = mne.read_epochs(os.path.join(d, f"{s}_{k}_meg-epo.fif"), preload=True)
        meg = e.get_data(picks=["mag"])
        sd = meg.std(-1).mean(0)
        med = np.median(sd)
        misc = e.copy().pick("misc")
        x = misc.get_data()
        active = [n for n, v in zip(misc.ch_names, x.std(-1).max(0)) if v > 0.01 and n not in ("MISC 030", "MISC 031", "MISC 032")]
        end = misc.get_data(picks=["MISC 014"])[:, 0]
        for i, ep in enumerate(end):
            j = int(np.argmin(ep)); w = np.clip(5 - ep[j - 8:j + 9], 0, None)
            cen = (j - 8 + (w * np.arange(17)).sum() / w.sum()) / e.info["sfreq"] if ep[j] < 2.5 else None
            btn = {n: [round(t / e.info["sfreq"], 3) for t in np.where(np.diff((misc.get_data(picks=[n])[i, 0] < 2.5).astype(int)) == 1)[0] + 1]
                   for n in ("MISC 024", "MISC 025")}
            low = {n: int((misc.get_data(picks=[n])[i, 0] < 2.5).sum()) for n in active}
            trials.append(dict(subject=s, cond=k, epoch=i + 1, event_sample=int(e.events[i, 0]), end_pulse_s=cen,
                               end_min_v=float(ep[j]), buttons=btn, low_samples=low))
        rows.append(dict(subject=s, cond=k, n=len(e), sfreq=e.info["sfreq"], ntimes=len(e.times), tmin=e.tmin,
                         nchan=e.info["nchan"], bads=e.info["bads"], meas_date=str(e.info["meas_date"]),
                         dig=len(e.info["dig"] or []), hp=e.info["highpass"], lp=e.info["lowpass"],
                         event_codes=sorted(set(e.events[:, 2].tolist())), drop=sum(1 for q in e.drop_log if q),
                         event_diff_min=int(np.diff(e.events[:, 0]).min()), first_event=int(e.events[0, 0]),
                         zero_var=[e.ch_names[c] for c in np.where(sd == 0)[0]],
                         flat=[e.ch_names[c] for c in np.where((sd < med / 20) & (sd > 0))[0]],
                         loud=[e.ch_names[c] for c in np.where(sd > 10 * med)[0]],
                         median_rms=float(med), active_misc=active))
        r = rows[-1]
        print(s, k, r["n"], r["ntimes"], r["meas_date"][:19], "bads", r["bads"], "zero", r["zero_var"], "flat", r["flat"],
              "loud", r["loud"], "misc", r["active_misc"], "codes", r["event_codes"], "dig", r["dig"], flush=True)
json.dump(dict(files=rows, trials=trials), open(out, "w"), indent=1, default=str)
ep = np.array([t["end_pulse_s"] for t in trials if t["end_pulse_s"] is not None])
print("end pulse centroid s: n", len(ep), "of", len(trials), "min %.4f median %.4f max %.4f" % (ep.min(), np.median(ep), ep.max()))
