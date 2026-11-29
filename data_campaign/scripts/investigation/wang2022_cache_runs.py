"""Cache magnetometers + gradiometers (1-20 Hz, 100 Hz) for each run, one run at a time (resumable).

Usage: cache_runs.py ROOT CACHE SUB [SUB ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402, F401  (puts the repository on sys.path)
import os
import sys
import time
import mne
import numpy as np
root, cache, subs = sys.argv[1], sys.argv[2], sys.argv[3:]
mne.set_log_level('error')
for sub in subs:
    for run in range(1, 61):
        out = f'{cache}/sub-{sub}_run-{run:02d}.npz'
        if os.path.exists(out):
            continue
        t = time.time()
        raw = mne.io.read_raw_fif(f'{root}/sub-{sub}/meg/sub-{sub}_task-RDR_run-{run}_meg.fif')
        ev = mne.find_events(raw, stim_channel='STI101', shortest_event=1)
        raw.pick(['mag', 'grad'])
        raw.load_data()
        raw.filter(1, 20, n_jobs=1)
        raw.resample(100, npad='auto')
        x = raw.get_data().astype(np.float32)
        np.savez(out + '.tmp.npz', x=x, ev=ev, first_samp=raw.first_samp, sfreq_orig=1000.0,
                 ch_names=np.array(raw.ch_names), meas_date=str(raw.info['meas_date']))
        os.replace(out + '.tmp.npz', out)
        del raw, x
        print(sub, run, f'{time.time() - t:.1f}s', flush=True)
