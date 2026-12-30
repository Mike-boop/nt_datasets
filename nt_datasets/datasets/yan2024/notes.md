# yan2024: four-talker spatial auditory attention (Mandarin), scalp EEG + simultaneous around-ear EEG

Explored and standardised 2026-11-28 (new-datasets batch). Scratch: `tmp/review/yan2024/` (R below).
Includes the ear-EEG release first planned as a separate dataset `zhu2025` (section 2): it is the cEEGrid montage
of the very same sessions.

## 1. Source
- Scalp: Yan Y, Xu X, Zhu H, Tian P, Ge Z, Wu X, Chen J (2024). Auditory Attention Decoding in Four-Talker
  Environment with EEG. Interspeech 2024, 432-436, doi 10.21437/Interspeech.2024-739 (`papers/yan2024.pdf`).
  Zenodo 10803229 "Four-speaker EEG dataset", `EEG_raw.zip` (8.78 GB), CC BY 4.0.
- Around-ear: Zhu H, Yan Y, Xu X, Ge Z, Tian P, Wu X, Chen J (2025). Using Ear-EEG to Decode Auditory Attention in
  Multiple-speaker Environment. ICASSP 2025, doi 10.1109/ICASSP49660.2025.10890810 (arXiv 2409.08710; no pdf in
  `papers/`). Zenodo 10803261 "ear-EEG dataset", `ear_raw.zip` (2.46 GB), CC BY 4.0.
- Code: github.com/xuxiran/AAD_4direction_code (commit 8264199) and github.com/zhl486/Ear_EEG_code (0c51a76,
  everything inside `ear.zip`). MATLAB/EEGLAB cutting (`preprocess/cuteeg.m`), envelopes and decoders
  (`analysis/matlab/code_env`), DenseNet/STAnet ASAD in Python. Read, not run.
- Raw speech audio is **not** released ("available on request" from the authors); only the authors' envelopes are
  (in both repositories, identical files). Standardised with the shipped envelopes as the stimulus (user,
  2026-11-28), as fuglsang2020/rotaru2024.

## 2. Layout; the ear-EEG is the same sessions
- `EEG_raw/sub1..sub16/{data.bdf, evt.bdf, recordInformation.json}`: Neuracle NeuSen W 64 BDF, 1000 Hz, one
  continuous recording per participant (66-92 min); `evt.bdf` is a BDF+ annotation file with the trigger codes.
- `ear_raw/sub1..sub16/{subN.Poly5, Record.xses}`: TMSi SAGA Poly5 v2.03 (float32), 500 Hz, 52 channels: UNI 01-32,
  BIP 01-04, AUX 1-1..3-3, SpO2, PLETH, HRate, Stat, TRIGGERS, STATUS, Counter. Only UNI 01-20 carry data (two
  cEEGrids, 10 electrodes each); the rest is all zero (dropped as unused ports). The file ends with 16 samples of
  zeros (counter reset), not used.
- **Simultaneous, same participants and trials** (R/yan2024/ear_sync.json, `scripts/newds/yan2024/ear_sync.py`):
  in all 16 participants the SAGA TRIGGERS channel holds the same events as `evt.bdf` (80-82 each, all matched;
  one corrupted code, sub5 code 12 read as 8); after a clock offset of -3.8 to +8.5 s the ear clock runs 18.0-19.5
  ppm slow against the scalp one, residual SD 0.7-0.9 ms (max 2.5 ms, about one ear sample); Record.xses start
  times equal the BDF start times to < 20 s on the same dates. The ICASSP paper says the scalp data "come from"
  the four-talker database. So zhu2025 is not a separate dataset: it is stored here as the `around-ear-eeg`
  montage (files `acq-aroundEar`), each montage cut at its own trigger.
- Download layout expected by the adaptor (any depth): `**/EEG_raw/sub*/data.bdf`, `**/sub*/sub*.Poly5` and
  `**/code_env/space_envall.mat` + `space_num.mat` (dataset.json downloads `yan2024`, `yan2024_ear` and
  `yan2024_envelopes`; the latter is the new `github` download source: raw files at a pinned commit).

## 3. Stimulus <-> trial mapping (verified)
- 40 trials of 60 s per participant; the trigger code is the trial number 1-40 (`cuteeg.m` names each epoch by its
  code), each trial has a start and an end trigger with the same code, 60.004-60.022 s apart.
- `code_env/space_num.mat` (40 x 4): row = trial code; column 1 the attended envelope, columns 2-4 the three
  ignored envelopes (`envelope_process_neu.m`: `Envelope_att = space_env(space_num(:,1),:)`,
  `unattnum = space_num(tr,2:4)`). `space_envall.mat` (80 x 3840): the 80 envelopes, 60 s at 64 Hz.
- Attended loudspeaker: `code_space/sb_dir/1.mat` `dire` = 1 for trials 1-10, 2 for 11-20, 3 for 21-30, 4 for
  31-40 (the same file is loaded for every participant: "the experimental order differs per subject, but trial
  labels 1-40 always correspond to the same audio"). Paper: LS1 +30 deg, LS2 -30, LS3 +90, LS4 -90; Fig. 1 (top
  view, monitor ahead) puts LS1 and LS3 on the listener's right. So `attend_side` right for codes 1-10 and 21-30.
- Block design: each participant heard four blocks of 10 trials with one attended loudspeaker per block, blocks and
  trials within a block in a participant-specific order. `run` (trial) = the trigger code, not the recording
  order (the order is in the provenance `onset_s`).
- Ignored talkers' directions (inferred, not documented): trials t and t + 20 use the same four envelopes with
  another attended one. Reading columns 2-4 as the remaining loudspeakers in ascending order is the only reading
  under which every talker keeps its loudspeaker in both trials of all 20 pairs (checked for all pairs); recorded in
  the provenance as `ignored_azimuth_deg_inferred`, not used for anything else.
- Talkers: envelope rows come in four blocks of 20 (`talker1..4`, `seg01..20`). Rows k and k + 40 correlate at
  r = 0.999 (talker3 = talker1 F0-shifted, talker4 = talker2 F0-shifted, the same recordings); each trial plays
  one segment of each talker. The paper lists the combination as female, male, female higher F0, male higher F0,
  which suggests talker1 = female, talker2 = male; not verifiable without audio, so the neutral names are kept.
- Missing or extra data: sub11 code 7 and sub13 code 22 have an extra start trigger with no end (an aborted start,
  later presented completely; skipped, listed in `aborted_presentations`); sub14 code 12 was presented completely
  twice: both kept, the earlier as trial 112 (`repeat_of` 12), the later as 12 (the one `cuteeg.m` uses).

## 4. Speech features available
- The authors' envelopes only: 8 band-pass filters 150-8000 Hz equally spaced on the ERB scale, Hilbert envelope,
  ^0.3, 8 Hz low-pass, averaged over bands; 64 Hz; each 60 s from the speech onset (paper 2.4, never the audio).
  Written as feature `envelope` (npz) per talker segment; names `talker<g>_seg<nn>`.
- No audio, transcripts or word timing.

## 5. Neural data
- Scalp: 59 EEG (10-20 extended; no CPz, AFz) + `ECG` + HEOR, HEOL, VEOU, VEOL. BDF unit field reads "?V"
  (a mis-encoded µV), so MNE reads microvolts as volts: scaled by 1e-6 (1-40 Hz SD 3-15 µV per channel, plausible).
  `ECG` shows no cardiac rhythm and correlates most with VEOL (r 0.6-0.9): probably the nose-tip electrode the
  ICASSP paper names as the scalp reference; kept as `misc` under its shipped name. EOG are four unipolar
  electrodes: renamed HEOG_right, HEOG_left, VEOG_upper, VEOG_lower (type eog).
  Recording reference: not a channel, not documented; the smallest amplitudes are at Cz/CP1/CP2/Pz, consistent with
  the Neuracle default near CPz. Positions: `standard_1005` template (no digitisation).
- Around-ear: UNI 01-20 in µV (Poly5 unit "µVolt"), scaled to V. The 20 channels sum to zero in every sample: the
  data are stored as the common average of the 20 electrodes (the papers' "re-referenced to the common average").
  Ground on the wrist. UNI number -> cEEGrid electrode (and left/right ear) is not documented: channels keep the
  shipped names, no positions.
- Bad channels (`BADS` in the adaptor; R/yan2024/bads.json, bads.png, `scripts/newds/yan2024/bads.py`): medians
  over the 40 trial windows; flat (< 1 µV, ear < 0.5 µV in 1-40 Hz), or > 5x the montage median SD in 45-200 Hz,
  or in 1-40 Hz outside the blink-dominated Fp/AF row. Scalp: sub1 FCz Cz Pz P3 (near-flat), sub2 AF8 CP2, sub3 T8,
  sub8 CP2, sub9 PO4 PO6 PO8 O1 O2, sub10 AF8, sub13 AF3 Pz, sub14 CP1 Pz P5, sub15 PO6, sub16 Pz POz. Ear: sub8
  UNI 10; sub15 UNI 01 and UNI 02 (mV-scale): through the stored average they leak ~350 µV into every sub15 ear
  channel, so re-reference without the bads (CAR over UNI 03-20 gives 3-4 µV).

## 6. Alignment
- Triggers: paradigm PC -> Neuracle trigger box -> synchroniser -> amplifier (paper Fig. 1): software-timed
  codes sent by the presentation program; the same pulses reach the SAGA trigger input. No stimtrack or audio copy
  in either recording. `cuteeg.m` epochs [0, 60] s from the start trigger ("the EEG records the falling edge, the
  trigger 3 s after the trial starts", i.e. after a 3-s lead-in).
- Shipped timing kept: trial = start trigger to + 60 s (the envelope length), scalp and ear each at their own
  trigger. `alignment_method` `sw_trigger`.
- Start-end interval 60.004-60.022 s (mean +12.7 ms, SD 4.4 ms over 642 presentations, no trend over trials or
  participants). Both EEG clocks agree to 19 ppm (1 ms per minute), so the excess is on the presentation side: a
  constant end-trigger delay or a sound-card clock ~210 ppm slow; not separable without audio. Not corrected (it
  would be at most 13 ms at the end of a trial). Per-trigger jitter ~3.1 ms (4.4/sqrt 2) in the provenance.
- Scalp vs ear: offset seconds, ear clock 18-19.5 ppm slow (1.1 ms per 60-s trial, not corrected), residual SD
  < 1 ms: the montages are in sync to about a sample of the ear rate. Some ear trigger codes are corrupted (e.g. sub5 event 67, fixed by hand in the authors' ear `cuteeg.m`):
  the adaptor matches by time (most common offset over same-code pairs, linear fit, snap within 10 ms), not code.

## 7. Cross-subject duration check
Every trial plays the same 60 s; the start-end intervals (section 6) are the only duration evidence: ~13 ms
excess with ~4 ms jitter, the same in all participants.

## 8. Data size
681 MB per participant standardised (scalp 15 MB + ear 2.4 MB per trial), ~11 GB in total. Listening time
16 x 40 x 60 s = 10.7 h (+ 1 min, sub14's repeat) per montage.

## 9. Open questions (defaults taken)
- Sound-card drift vs end-trigger delay (section 6): default no correction.
- Talker sex labels (section 3): default neutral talker1..4.
- `ECG` = nose electrode (section 5): default keep the shipped name, type misc.
- UNI -> cEEGrid electrode mapping: default shipped names, no positions; ask the authors if needed.

## 10. Validation (2026-11-28, run-2 validator 3cf81a8, average reference, bads interpolated)
Figures and full json: R/yan2024/run2/validation/validation.png (scalp), R/yan2024/run2/validation_ear/
validation.png (around-ear); trimmed copies `validation.json`, `validation_around-ear-eeg.json` here.
Envelope-only stimuli at 64 Hz: only the low tier and 0.5-8 Hz coherence are testable.
- Scalp: **low tier pass**, mean r 0.035, 13/16 subjects significant (sub3, sub4, sub13 not), group p 0.02
  (circular) / 0.048 (mismatch); grand TRF: flat to 100 ms, one clear fronto-central peak at 156-170 ms, nothing
  structured at negative lags; envelope coherence significant in 16/16. Offset vs the accou2023 template +8 ms
  pooled (median subject +11 ms, CI -10..+97 ms, 10 of 16 estimable): no shift detectable at this resolution.
- Around-ear: **low tier pass**, mean r 0.014, 6/16 subjects significant, coherence 12/16; TRF weak and broad.
- Attended vs ignored (`aad_backward.json`, `scripts/newds/yan2024/aad_backward.py`: the authors' stimulus
  reconstruction re-implemented, 2-8 Hz, 64 Hz, lags 0-500 ms, leave-one-trial-out): scalp 4-way 60-s accuracy
  **76.0%** (42.5-100% per subject; paper 77.5%), r_att 0.057 vs r_ign -0.006, attended > mean ignored in 16/16;
  around-ear **39.3%** (25-55%; paper 41.3%), attended > ignored in 15/16. This confirms the trial -> envelope and
  attended-talker mapping in both montages and matches the papers.
- Hours: 10.7 h per montage, 40 min per participant (sub14 41 min).

## Alignment grade
**medium**: software start triggers (trial-code pulses through the Neuracle trigger box, no audio copy), shipped
timing kept with no correction; validation confirms it (low tier passes, TRF peak 156-170 ms, nothing at negative
lags, offset vs accou2023 +8 ms, backward AAD at the published accuracy).
