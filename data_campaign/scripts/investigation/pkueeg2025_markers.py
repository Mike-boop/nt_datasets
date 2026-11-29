"""Parse every vhdr/vmrk/events.tsv: channel lists, n samples, markers, pairs; output tables."""
import sys, csv, re, json
from pathlib import Path
from collections import Counter

root = Path(sys.argv[1]); outdir = Path(sys.argv[2])
aud = {int(r['story'][6:]): float(r['dur']) for r in csv.DictReader(open(outdir / 'audio_info.tsv'), delimiter='\t')}
trials, files = [], []
chsets = Counter()
for vhdr in sorted(root.glob('sub-*/ses-*/eeg/*_eeg.vhdr')):
    sub, ses = vhdr.parts[-4], vhdr.parts[-3]
    txt = vhdr.read_text(encoding='utf-8')
    chs = re.findall(r'^Ch\d+=([^,]*),([^,]*),([^,]*),(.*)$', txt, re.M)
    nch = len(chs)
    chsets[(ses[-1] if ses != 'ses-day3' else '3', tuple(c[0] for c in chs), tuple(set(c[2] + c[3] for c in chs)))] += 1
    neeg = vhdr.with_suffix('.eeg').stat().st_size // (4 * nch)
    vmrk = vhdr.with_suffix('.vmrk').read_text(encoding='utf-8')
    mk = re.findall(r'^Mk\d+=([^,]*),([^,]*),(\d+),(\d+),(\d+)', vmrk, re.M)
    types = Counter(m[0] for m in mk)
    stim = [(m[1], int(m[2]) - 1) for m in mk if m[0] == 'Stimulus']   # 0-based sample
    ev = list(csv.DictReader(open(str(vhdr).replace('_eeg.vhdr', '_events.tsv')), delimiter='\t'))
    codes = [s[0] for s in stim]
    files.append(dict(sub=sub, ses=ses, nch=nch, n_samples=neeg, dur_s=neeg / 1000, n_markers=len(mk),
                      types=dict(types), n_stim=len(stim), codes=' '.join(c.replace('S', '').strip() for c in codes),
                      n_events=len(ev), maxpair=max(int(e['candidate_pair_count']) for e in ev)))
    # for each event: find start/end markers
    for e in ev:
        on = int(e['sample']); dur = float(e['duration'])
        idx = [i for i, s in enumerate(stim) if s[1] == on]
        code = stim[idx[0]][0] if idx else None
        end = on + round(dur * 1000)
        idx2 = [i for i, s in enumerate(stim) if s[1] == end]
        sid = e['story_id']
        a = aud.get(int(sid)) if sid != 'n/a' else 300.0
        trials.append(dict(sub=sub, ses=ses, type=e['trial_type'], story=sid, code=code,
                           end_code=stim[idx2[0]][0] if idx2 else None, onset=on, dur=dur, audio=a,
                           excess_ms=round((dur - a) * 1000, 3), end_s=on / 1000 + dur, rec_end=neeg / 1000,
                           past_end=on + dur * 1000 > neeg, order=None))
with open(outdir / 'files.tsv', 'w', newline='') as h:
    w = csv.DictWriter(h, fieldnames=list(files[0]), delimiter='\t'); w.writeheader(); w.writerows(files)
with open(outdir / 'trials.tsv', 'w', newline='') as h:
    w = csv.DictWriter(h, fieldnames=list(trials[0]), delimiter='\t'); w.writeheader(); w.writerows(trials)
for k, v in chsets.items():
    print(v, k[0], len(k[1]), k[2], ' '.join(k[1]))
