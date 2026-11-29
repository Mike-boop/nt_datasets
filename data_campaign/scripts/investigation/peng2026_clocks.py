"""Per run: Mac-log START->STOP span vs sample-count duration (epochs.xml), and log arrival vs ECI marker for TBEG."""
import sys
import re
import glob
import numpy as np
import pandas as pd

X = sys.argv[1]
TS = re.compile(r"^(\d\d):(\d\d):(\d\d)\.(\d{3})\.(\d{3}):")


def ts(line):
    m = TS.match(line)
    h, mi, s, ms, us = map(int, m.groups())
    return h * 3600 + mi * 60 + s + ms / 1e3 + us / 1e6


def ev_time(s):
    neg = s.startswith("-")
    h, mi, rest = s.lstrip("-").split(":")
    v = int(h) * 3600 + int(mi) * 60 + float(rest)
    return -v if neg else v


rows = []
for mff in sorted(glob.glob(f"{X}/sub-*/eeg/*_eeg.mff")):
    log = glob.glob(f"{mff}/log_*.txt")[0]
    lines = open(log, encoding="utf-8", errors="ignore").read().splitlines()
    start = stop = None
    arr, mark = [], []
    for i, ln in enumerate(lines):
        if "EEG START RECORDING" in ln:
            start = ts(ln)
        if "EEG STOP RECORDING" in ln and stop is None:
            stop = ts(ln)
        m = re.search(r"Event: (-?[\d:.]+), TBEG", ln)
        if m and TS.match(ln):
            arr.append(ts(ln) - start)
            mark.append(ev_time(m.group(1)))
    xml = open(f"{mff}/epochs.xml").read()
    begins = [int(v) for v in re.findall(r"<beginTime>(\d+)", xml)]
    ends = [int(v) for v in re.findall(r"<endTime>(\d+)", xml)]
    dur = sum(e - b for b, e in zip(begins, ends)) / 1e6
    arr, mark = np.array(arr), np.array(mark)
    ok = mark > 0
    slope = np.polyfit(mark[ok], arr[ok] - mark[ok], 1)[0] * 1e6 if ok.sum() > 2 else np.nan
    rows.append(dict(run=mff.split("/")[-1][:28], n_epochs=len(begins), sample_dur=dur,
                     log_span=(stop - start) if stop else np.nan,
                     span_minus_dur_ms=((stop - start) - dur) * 1e3 if stop else np.nan,
                     ppm_span=((stop - start) / dur - 1) * 1e6 if stop else np.nan,
                     n_tbeg=len(mark), n_tbeg_valid=int(ok.sum()), arr_vs_mark_ppm=slope))
df = pd.DataFrame(rows)
pd.set_option("display.width", 250, "display.max_rows", 200)
print(df.round(2).to_string())
df["grp"] = np.where(df.run.str[4:6].astype(int) < 10, "01-09", "10-30")
print(df.groupby("grp")[["span_minus_dur_ms", "ppm_span", "arr_vs_mark_ppm"]].describe().round(1).T)
df.to_csv(sys.argv[2], index=False)
