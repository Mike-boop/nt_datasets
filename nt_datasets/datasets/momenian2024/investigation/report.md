# momenian2024: stimulus rebuilt per participant from sentence triggers, and the ~20-30 ms late response (2026-11-22, written up 2026-11-29)

**Sign convention.** TRF match offset d (`docs/VALIDATION.md`): d > 0 = the momenian2024 response comes d later than the
reference's (the onset is early, or the response is slower). DNN offsets have the opposite sign (negative = EEG late).
Trigger gaps: next trigger - trigger - sentence duration (> 0: a pause between sentences).

**Summary.** The story was played **sentence by sentence** (535 wavs, one software trigger per sentence, STIM2), not as
the continuous Part wavs of v1.1.1. Gaps between sentences (median 8.5 ms, -4.5..23.6 ms) add up to 0.8-1.9 s per
~5-min Part, so a continuous wav from the first trigger is up to ~1.9 s late by the end of a Part; the EEG confirms it
(the response ridge slides from ~0.3 to ~1.0 s through each Part). The adaptor keeps the EEG continuous and builds the
stimulus **per participant and Part** by placing each sentence wav at its own trigger; the EEG then shows a vertical
ridge at +0.20 s through every Part. New 2026-11-29 (1-15 Hz multichannel TRF match, 18 participants, run-2 copy):
the response is **+31.8 ms (95% CI 27.9-36.1)** later than fuglsang2018's, the same in every Part (+31..+33 ms) and
in both trial halves (late minus early +2.3 ms, CI -2.0..+6.5: no drift), consistent with the DNN (-21 ms) and the
validator's P1/N1 latencies (+23/+26 ms). An unmeasured trigger-to-sound latency and older listeners' slower
responses cannot be separated; documented, not corrected. Grade poor.

## 1. Question
1. The v1.1.1 run wavs are continuous, but the triggers mark sentences: what was played, and what is the stimulus as
   heard?
2. With the stimulus placed at the sentence triggers, is the timing consistent through each Part (no slide), and is
   the absolute latency plausible?

## 2. Data
- OpenNeuro ds004718 v1.1.2 (sentence wavs, trigger table xlsx, EEG of 51 participants, Neuroscan 64 ch, 1000 Hz;
  six `.fdt` files truncated upstream; HK031 has no EEG). Downloads deleted.
- Explorer caches and results in `tmp/review/momenian2024/` (`match.json`, `sentence_table.csv`, `lagdrift*`,
  `warpcheck*`, figures).
- Run-2 copy `tmp/review/momenian2024/run2/standardised` (194 trials, 15.8 h) and its validation (`run2/validation`).
- New check: subjects 1-4, 6-18, 20 of the run-2 copy (72 trials), 1-15 Hz statistics cached in
  `tmp/review/momenian2024/investigation/` (12 MB); reference fuglsang2018 (6 subjects, hardware triggers verified
  against a stimtrack, grade good), the cache of batch A.

## 3. Method
Scripts in `data_campaign/scripts/investigation/` (`momenian2024_*.py` moved from `tmp/review/momenian2024/{scripts,
std_scripts}` and `tmp/review/scripts/`, paths replaced by `paths.R`; they read the deleted download and caches).
1. Trigger matching (longest common subsequence of codes, then a timing check against the median timeline):
   `momenian2024_match.py`; gaps and per-subject drift / jitter fit: `momenian2024_gaps.py`; trigger timeline per
   subject vs the median: `momenian2024_steps_plot.py`.
2. EEG check of the alignment models (continuous wav from the first trigger; linear map per Part; piecewise-linear
   between triggers), FC/C channels re mastoids, 1-8 Hz, 100 Hz, 40-s windows: `momenian2024_warpcheck.py`,
   `momenian2024_warpcheck_plot.py`.
3. Check of the adaptor's stimulus ("placed") vs the concatenated wavs, 100-s windows: `momenian2024_lagcheck.py`,
   `momenian2024_lagsummary.py`.
4. Validation summary and P1/N1 latencies against herrmann2025 / weissbart2019: `momenian2024_summary.py`; DNN
   offset: `data_campaign/scripts/dnn_offsets.py` (accou2023 classifier).
5. New 1-15 Hz TRF match (repository tools; `trf_offset.py` now matches channel names case-insensitively, so the
   Neuroscan `FZ`, `FP1` pair with `Fz`, `Fp1`; 56 channels in common):
   ```
   python -I data_campaign/scripts/investigation/trf_stats.py <run2 standardised> <R>/momenian2024/investigation/trf_stats \
       --halves --jobs 2 --subjects 1,2,3,4,6,7,8,9,10,11,12,13,14,15,16,17,18,20
   python -I data_campaign/scripts/investigation/trf_offset.py <R>/momenian2024/investigation/trf_stats \
       <R>/fuglsang2018/investigation/trf_stats <R>/momenian2024/investigation/trf_offset --name momenian2024 \
       --ref-name fuglsang2018 --block 1 --condition-tokens clear
   ```

## 4. Results
### 4.1 Sentence-by-sentence playback
- 535/535 sentence triggers matched in 50 participants (HK005: 1.067-1.070 never played, 1.065 cut 191 ms short).
- Gap = next trigger - trigger - sentence duration: median **8.5 ms**, 1st-99th percentile -4.5..23.6 ms; steps of
  0, +-1, +-8-9, +-15-17 ms (a ~16 ms timer): software timing. Per subject: gap0 7.7-9.5 ms, jitter SD 6.3-8.7 ms
  (median 7.0), within-sentence drift +117 ppm median (each estimate SE ~200 ppm; 0.9 ms over the longest sentence:
  not corrected).
- Accumulated over a Part: 0.78 / 1.36 / 1.82 / 1.00 s (Parts 1-4, median subject). Per subject the trigger timeline
  random-walks +-50-150 ms around the median; pauses > 100 ms in five participants (up to 918 ms, HK025).

![Sentence gaps](sentence_gaps.png)
*Gap after each sentence for all subjects (top) and its histogram (bottom): look at the ~8.5 ms median with a
spread of -5..+24 ms, i.e. no continuous playback.*

![Trigger timelines per subject](trigger_steps_per_subject.png)
*Each subject's trigger time minus the median timeline, per Part: look at the random walk of +-50-150 ms that a
single shared stimulus (or a linear stretch) would leave uncorrected.*

### 4.2 The EEG follows the placed stimulus
- Continuous wav from the first trigger: the response ridge slides from ~0.3-0.5 s to ~1.0 s lag across each Part.
  Linear stretch per Part and piecewise-linear maps: vertical ridge at ~0.2 s. Placement per sentence (the adaptor):
  vertical ridge, grand peak at **+0.20 s in all four Parts**; grand-mean r 0.034 / 0.027 / 0.026 / 0.039 vs
  0.024 / 0.017 / 0.023 / 0.037 piecewise-linear, higher in 152 of 199 subject-Parts.
- Adaptor output vs concatenated wavs (5 participants, 100-s windows): placed peaks at +0.20 s in every window
  (late-window 0.02-0.04 s values are the early peak of the band-passed cross-correlation); concatenated: no stable
  ridge (window peaks -0.45..+1.39 s).

![Alignment models](warpcheck_models.png)
*Envelope-EEG cross-correlation in 40-s windows (rows: Part time; columns: lag), pooled over 51 subjects, for the
continuous wav (A0), a linear map per Part (A1) and the piecewise map between triggers (B): look at the slanted ridge
of A0 and the vertical ridges of A1/B, B the sharpest.*

![Adaptor stimulus vs concatenated wavs](std_lagcheck_pooled.png)
*Cross-correlation per 100-s window and Part, the adaptor's placed stimulus (top) vs the concatenated wavs (bottom),
5 participants: look at the constant +0.20 s ridge with placement and its absence without.*

### 4.3 The response is ~30 ms late, constantly
- 1-15 Hz match against fuglsang2018 (18 participants): **+31.8 ms (95% CI 27.9-36.1)**, median participant +30.3 ms;
  13/18 with tight CIs at +8..+43 ms (e.g. 1: +33 [30, 37], 12: +30 [29, 31], 14: +40 [36, 49]); 11, 13, 15, 16, 18, 20
  have wide CIs (15 at -153 ms on a neighbouring cycle). Reference LOSO calibration -10..+14 ms.
- Per Part: +32.7 / +31.6 / +32.5 / +31.1 ms. Trial halves +30.5 vs +32.8 ms, late minus early +2.3 ms (CI -2.0..+6.5),
  i.e. +16 ppm: no drift within Parts.
- Morphology: the GFP rise and the first peak (~50 ms) nearly coincide with fuglsang2018's, while the later
  fronto-central N1/P2 (~110 / 180 ms) come ~30-40 ms later than the reference's (~85 / 145 ms). An onset error
  would shift all components equally; a later-component delay fits slower responses in older listeners. Not
  conclusive at this resolution.
- Independent estimates: DNN (accou2023 classifier, 47 subjects) -21.2 ms (CI -24.2..-18.1); validator P1/N1
  57.5 / 115.3 ms vs herrmann2025 34.7 / 88.6 and weissbart2019 34.8 / 88.9 ms (+23 / +26 ms).
- Run-2 validation: low tier (r 0.036, 38/50 subjects), mlr/brainstem fail; 0.5-8 Hz template offsets not indicative.

![TRF match offsets](trf_offsets.png)
*Multichannel match curves per participant and mean (left), per-participant offsets with trial-bootstrap CIs
(middle; grey: fuglsang2018 LOSO range) and pooled offsets per Part, condition and trial half (right): look at
every split at +31..+33 ms, far outside the reference's calibration range, and no change between halves.*

![TRF waveforms](trf_waveforms.png)
*1-15 Hz fronto-central TRF and GFP of momenian2024 (18 participants) and fuglsang2018 (6): look at the similar onset
and first peak but the later N1/P2 in momenian2024.*

## 5. Alternatives considered
- **Continuous v1.1.1 wav from the first trigger**: rejected (up to 1.9 s late; slanted ridge).
- **One linear stretch per Part** (+3400..+5100 ppm): leaves the per-subject random walk (median max error 29 ms,
  90th percentile 44 ms, up to 0.9 s with pauses).
- **Splicing the EEG at the sentence triggers** (the explorer's proposal): equivalent alignment, but it makes the
  stored EEG discontinuous; rejected in favour of a per-participant stimulus with the EEG untouched.
- **Correcting the ~20-30 ms delay**: not done; brain-based, the dataset passes the low tier without it, and part or
  all of it may be the listeners' age (morphology above).

## 6. Decision
- Default: EEG per Part continuous and untouched, cropped from the Part's first sentence trigger; stimulus
  `HK<id>_part<p>` built per participant by placing each sentence wav at its trigger (silence in gaps; a sentence is
  cut where the next one starts); mono (L+R)/2; HK005 Part 1 stops at the 1.066 trigger; sidecar `sw_trigger`,
  `jitter_ms` 7, `drift_ppm` null. No option builds the continuous wav (it is not what was played).
- Decided by the coordinator on 2026-11-22 (notes §10, "user asleep; revisit"); grade **poor** (software triggers,
  DNN / TRF latency offsets documented, not applied, their cause not separable) accepted by the user 2026-11-24.

## 7. Caveats
- The per-sentence placement uses only the triggers; its EEG checks (ridge at +0.20 s, r gains) are confirmatory.
  ~7 ms software jitter per sentence limits the high tiers.
- The ~30 ms offset is relative to young adults (fuglsang2018); with no stimtrack, trigger-to-sound latency and
  ageing cannot be separated. The match used 18 of 51 participants and 6 reference subjects.
- The defaults were set while the user was away ("revisit" in notes §10); the grade was accepted later, the
  per-participant stimulus design itself has no recorded user sign-off beyond that.
- The moved scripts read the deleted download; only the new TRF match ran on the current run-2 copy.
