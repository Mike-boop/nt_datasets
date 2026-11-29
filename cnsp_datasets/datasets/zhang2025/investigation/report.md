# zhang2025: rebuilt trial mapping and the weak-TRF check (2026-11-24, 2026-11-28/29)

**Sign convention** (`docs/VALIDATION.md`, offset): d > 0 = the EEG response comes d later than expected (or than
the reference's), i.e. the onset is earlier than the sound.

**Summary.** The adaptor standardises the raw OpenBCI recordings (original reference, events, photodiode), cut
where the authors cut their shipped trials. The raw files are named inconsistently, so the shipped trial → raw
segment mapping was rebuilt from the EEG itself (3287 of 4976 trials, best r
median 0.51 vs runner-up ≤ 0.19). The onset stays the authors' cut (1.023 s after the screen photodiode). The
2026-11-28 check found no offset (r-vs-shift peak 0 ms, CI -203..+172; GFP peak 156 ms as fuglsang2018's): the low
validation scores are weak ear-EEG signal, not misalignment. No correction. Grade medium.

## 1. Question
1. The `trialinfo/` raw files (`S<ss>_T<tt>.mat`) do not follow the shipped subject/trial ids (by name only ~5% match),
   so which raw recording, and which 30-s segment, is each shipped trial?
2. Run-2 validation flagged BAD-FIT: TRF inside the null band, validator offset +96 ms (CI +2..+97), 14/66 subjects
   significant. Is the timing wrong?

## 2. Data
- Download (4 zips): shipped preprocessed trials (`eeg/dataset-001-subject-SSS-trial-TTT.npy`, 125 Hz, cEEGrid
  16 channels) and the raw `trialinfo/` recordings (EEG + aux photodiode on separate LSL streams).
- Run-2 standardised copy (`tmp/review/zhang2025/run2/standardised`, `run2-validation` worktree commit `3cf81a8`):
  66 subjects, 3287 trials of 30 s (27.4 h), average reference over the good ear channels; attended (trial-start)
  talker, unattended talkers and their mixture.
- Reference: fuglsang2018 (hardware triggers, grade good), 6 subjects, run the same way. Other ear-EEG datasets for
  SNR: geirnaert2025 (ear), nguyen2025 (ear).

## 3. Method
1. Mapping (2026-11-24): `python -m cnsp_datasets.datasets.zhang2025.alignment.make_mapping <download>` (sliding
   1-8 Hz correlation of each shipped trial over every raw recording with the same task, attended talker and initial
   direction; keep best r > 0.3, margin ≥ 0.15 over the runner-up, one trial per recording) → `alignment/mapping.csv`;
   figure `python -I data_campaign/scripts/investigation/zhang2025_mapping_plot.py <png>`.
2. Photodiode vs cut (2026-11-24, scratch scripts `tmp/review/scripts/zhang2025/`): first aux rise vs the located cut;
   LSL timestamp fit (`clockfit.py`).
3. 0.5-8 Hz battery on the run-2 copy (`data_campaign/scripts/investigation/`): `python -I extract.py zhang2025 2`,
   `analyse.py zhang2025 --max-shift 1.0`, `plot.py zhang2025`: wide TRF vs null, CV r vs global shift (±1 s),
   features, mapping test (each held-out trial against the subject's other stimuli).

## 4. Results
### 4.1 Mapping
- 3287 trials of 66 subjects mapped; scores bimodal: best r median 0.512 (min 0.301), runner-up median 0.093
  (max 0.191), smallest margin 0.198 (threshold 0.15). `make_mapping.py` reproduces `mapping.csv` exactly.
- Independent checks: every subject's trials come from one MCOS subject id; in 66/66 subjects the LSL start times
  increase with the shipped trial number; the raw object's task class matches the shipped task in every trial.
- 1689 shipped trials have no raw counterpart (best r ≤ 0.30; subjects 15, 26-30, 64-70 entirely) and 1689 raw
  recordings match no shipped trial (possibly the withheld participants); neither is used.

![Mapping scores](mapping_scores.png)
*Best vs runner-up 1-8 Hz correlation per mapped trial (left) and their distributions (right), with the acceptance
thresholds: look at the gap between the clusters (runner-up ≤ 0.19, best ≥ 0.30); no trial is near a threshold.*

### 4.2 Onset
- The authors' cut lies **1.023 s after the first photodiode rise** (median; IQR 1.012-1.032 s; 3280 trials); the
  second rise lies at cut + event time (median -8 ms, IQR -20..+6 ms). So t = 0 is a fixed ~1.02 s after the
  trial-start flash; the ~20 ms spread is LSL inter-stream jitter. The sound is not recorded.
- Drift not measurable (LSL timestamp vs sample index: +79 ppm median, IQR -19..+225, 6.7 ms residual SD = timestamp
  jitter); ≤ 3 ms over a 30-s trial for a typical crystal.

### 4.3 No offset (2026-11-28)
- CV r vs global shift: group peak **0 ms** (95% CI -203..+172 ms), like fuglsang2018 (0 ms). Per-subject peaks are
  noise (median +80 ms, IQR -159..+346).
- Wide-TRF GFP peaks at 156 ms, as fuglsang2018's; shifting by the validator's +96 ms would put it at ~60 ms. The
  validator's +96 ms is a GFP-template artefact at low SNR. Resolution ~±200 ms.

![CV r vs shift](r_vs_shift.png)
*CV r of a 0-0.4 s model against a global stimulus shift, per subject (thin), mean (blue) and fuglsang2018 (scaled,
dashed): look at the two means peaking together at 0 ms.*

![TRF GFP as shipped and shifted](trf_before_after.png)
*Wide-TRF GFP / null median, subject mean, as shipped (left) and shifted by the validator's -96 ms (right), against
fuglsang2018 (dashed): look at the peak coinciding with fuglsang2018's at 156 ms only as shipped.*

![Per-subject offsets](offsets_per_subject.png)
*Per-subject CV r-vs-shift peaks (bootstrap CIs) and GFP peak latencies: look at the CIs spanning most of ±1 s;
single subjects carry too little signal to estimate an offset.*

### 4.4 Mapping test, features and SNR
- The own stimulus scores above the median of the subject's others in 53/66 subjects (p 6e-7); per 30-s trial rank 1
  in 3% (chance 2%).
- The three-talker mixture tracks better than the trial-start attended talker (CV r 0.0091 vs 0.0069, 44/66,
  p 0.011); attended > unattended in 42/66 (p 0.018). Attention switches within trials blur the attended regressor.
- SNR comparable to other ear-EEG: zhang2025 r 0.0069 (23% of subjects significant, 0.44 h, ~16 channels),
  geirnaert2025 ear 0.0083 (50%, 1 h), nguyen2025 ear 0.0121 (26%, 0.5 h).

![Mapping test and features](mapping_features.png)
*Rank of each trial's own stimulus among the subject's stimuli (left) and CV r per envelope feature (right): look at
the excess of low ranks and mixture ≥ attended > unattended.*

## 5. Alternatives considered
- **Map by file name**: rejected (~5% of trials match their raw file by name).
- **Cut at the photodiode** (instead of the authors' cut): rejected; it would add the ~20 ms LSL jitter and is not
  closer to the sound (the audio latency relative to the flash is unknown either way).
- **An onset correction of +96 ms** (validator): rejected; a low-SNR GFP-template artefact (4.3).
- **Excluding the dataset or subjects on timing grounds**: rejected; the signal is weak, not misaligned.

## 6. Decision
- The adaptor reads the raw OpenBCI recording from the authors' cut, located sample-exactly through
  `alignment/mapping.csv` (`alignment_method` `onset_only`), 30 s per trial; no correction. User 2026-11-24; confirmed 2026-11-29 after the
  investigation.
- Grade **medium** ("weak, ear-EEG"): onsets the authors' cut, 1.02 s after a hardware photodiode on a separate LSL
  stream (sound not recorded), validation consistent with no offset at ±200 ms resolution.

## 7. Caveats
- The mapping is EEG-derived but not brain-response-derived: it matches identical preprocessed and raw EEG, so it is
  not circular in the TRF sense; still, 1689 shipped trials could not be mapped and are not in the standardised data.
- The timing test resolves only ~±200 ms; a smaller audio-output latency cannot be excluded.
- The photodiode and drift numbers come from 2026-11-24 scratch scripts (`tmp/review/scripts/zhang2025/`), not moved
  here; their results are in `notes.md` section 6.
- When the third talker of tasks 5 and 7 starts relative to its wav is undocumented (open question 3).
