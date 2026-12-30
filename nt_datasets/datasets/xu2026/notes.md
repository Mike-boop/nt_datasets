# xu2026: USTC dichotic Mandarin two-talker AAD / brain-assisted speech enhancement EEG (Neuroscan 64 ch)

Explorer report (sections 1-10; the adaptor is described in "Adaptor" at the end). Scratch: `R/xu2026/` (`R = /data_storage/gu08wuvu/datasets/tmp/review`): `download/`
(zips, `extracted/`), `work/` (64 Hz EEG and envelope caches), figures `R/xu2026/xu2026_trf_check.png` and
`R/xu2026/xu2026_fwd_trf.png`; scripts `R/scripts/xu2026/` (`ceo.py` marker/header parser, `prep.py`, `prep_audio.py`,
`trf.py`, `fwd.py`, `checks.py`, `qc.py`).

## 1. Source
- Zenodo 18366436 (concept 18366435), "Brain-Assisted Speech Enhancement Dataset and code USTC", published 2026-05-28,
  **CC-BY-4.0**, open access. Authors Xu Q, Zhang J, Sun M, Liang H, Li X, Zhang Y, Ling Z (USTC, Guangzhou Maritime
  University, iFLYTEK). Language `cmn`. 2 files: `USTCdataset.zip` (14 876 996 565 B), `BASE_AAD_code.zip` (758 140 B);
  md5 verified on download (woody slowpull, 2026-11-29).
- Paper: Q. Xu, J. Zhang, M. Sun, H. Liang, X. Li, Z. Ling, "Analysis of Brain-Assisted Speech Enhancement Models
  Incorporating Auditory Attention Decoding", IEEE/ACM TASLP 34:3073-3086, 2026 (IEEE Xplore document 11540442 from
  the bib key in the record). **No public PDF found** (no arXiv entry; the authors' earlier arXiv papers BASEN
  2305.09994 and 2311.13436 evaluate on a different dataset, 33 subjects BioSemi 128 ch, i.e. not this one). Not in
  `data_campaign/papers/`.
- Code (`BASE_AAD_code.zip`, read not run): PyTorch AADnet / LSR-CCA / Conv-TasNet pipelines. Relevant for us only
  `LSR_and_CCA/data/ustcdataset_process_improved.py` (how the trial table, audio files and attended side are used) and
  `USTCdataset.zip/test.m` (the EEGLAB preprocessing).
- Record text corrections: the Zenodo description says "recorded with Neuroscan, not BioSemi" (the shipped README is
  wrong on this) and "8196 Hz" sampling: **both README and record are wrong about the rate, the files are 1000 Hz**
  (header `SampleFreqHz = 1000`, `SampleTimeUsec = 1000`; file size = samples x 69 x 4 B agrees). The README also says the
  stimuli are 44.1 kHz; the wavs are **48 kHz**.

## 2. Layout
`USTCdataset.zip` (140 members, 16.9 GB unpacked):
- `README.md`, `test.m` (authors' MATLAB preprocessing: `loadcurry`, resample to 128 Hz, epoch 0-120 s on marker
  `"1".."20"`, 0.1-45 Hz FIR, drop HEO/VEO/TRIGGER/EKG/EMG, ICA + ICLabel, average reference), `group1.xlsx` (trial table).
- `Audio/`: 80 wavs `{f1,f2,m1,m2}_{1..20}.wav`, 48 kHz mono PCM16, **exactly 5 760 000 samples = 120.000 s each**
  (all 80), 920 MB. Four talkers (two female f1/f2, two male m1/m2) reading Xinwen Lianbo (CCTV news) scripts; 20
  segments per talker. Peak-normalised (peak 0.8913 = -1 dBFS in all 80 files), RMS -13.6 to -10.7 dBFS (median
  -11.7), leading silence (first sample above 2 % of the 99th percentile) 0 to 0.37 s (median 0.17 s).
- `EEG/s1..s18.cdt` plus `.cdt.dpa` (Curry 8 header), `.cdt.ceo` (events); `s1.cdt.cef` only for s1 (same format as
  `.ceo`, locations list). One continuous recording per subject (all 20 trials plus the breaks), 0.77-1.03 GB each,
  15.4 GB in total. Curry 8 format: little-endian float32, sample-major (`DataSampOrder = SAMP`), 69 columns, **no
  epoching**. MNE 1.9 `read_raw_curry(.cdt)` reads it (checked: memmap `np.memmap(f4, (n, 69))` equals MNE x 1e6
  to 1e-11 uV).
- **EEG is raw, continuous, DC-coupled** (not the preprocessed 128 Hz / ICA data the README describes; those are the
  authors' internal `.mat` and are not shipped). Header `AmplifierInfo`: "Synamps Headbox 1 ... LP-Filter: order 2
  Butterworth (Configuration: Quik-Cap 64)" (Neuroscan SynAmps + Quik-Cap), identical for all 18 files. MNE reports
  highpass 0 Hz, lowpass 500 Hz.
- `s1.cdt` is **inconsistent with its own header and events** (section 6): the file holds 3 132 700 samples while
  `.dpa` says 4 541 500 and `.ceo` positions refer to the longer recording. All other 17 files: file samples =
  `NumSamples` exactly. MNE's `read_raw_curry` reports 4541.5 s for s1 and would read past the end of the file.
- Licence: CC-BY-4.0.

## 3. Stimulus <-> trial mapping
- 18 subjects x 20 trials x 120 s. All 18 recordings are complete (20 trigger pulses each, section 6). 360 trials,
  12.0 h of stimulus per ear; authors drop 4 trials -> **356 trials, 11.87 h**. Subject demographics: normal hearing,
  20-35 years (README); sex, handedness, behavioural scores: not shipped.
- `group1.xlsx` (Sheet1, 360 data rows, columns `Subject` (`s1`..`s18`, first row of each block only), `Trial`
  (`"<k>、 <A>_<B>_<i>_<j>.wav"`), `attended` (`L`/`R`)). **Authors' code** (`ustcdataset_process_improved.py`): row
  `20*(s-1) + t` for 0-based trial t; **left ear = `<A>_<i>.wav`, right ear = `<B>_<j>.wav`**; `L` -> label 0
  (left attended), `R` -> label 1; EEG epoch = marker `"t+1"`. E.g. `s1` trial 1 `f1_f2_10_13.wav` = left
  `Audio/f1_10.wav`, right `Audio/f2_13.wav`, attended L.
- The names in the sheet are in ASCII-sorted file-name order (10, 11, ..., 19, 1, 20, 2, ...): the number `k` before
  the `、` is the listing position, not obviously the presentation order. The authors use it as the trigger number
  (marker `k`). **Checked on the EEG**: with this mapping a leave-one-trial-out envelope decoder trained on the
  attended stream reconstructs the attended side in 20/20 (s2), 19/20 (s13) and 16/20 (s1) trials (section 7); a wrong
  stimulus mapping or swapped sides would give chance.
- Design: each subject has one fixed talker pair, **fixed to the ears for the whole session** (s1: f1 left, f2 right,
  s2: f1 left, m1 right, ...: subjects 1-12 cover all 12 ordered pairs of the 4 talkers, 13-18 repeat 6 of them
  with different segments). **The attended ear strictly alternates: odd trial = L, even = R** (all 18 subjects;
  `test.m` builds the label as `mod(t,2)==0`). So the attended talker, the attended ear and the trial parity are
  perfectly confounded within a subject (a decoder could in principle use trial-parity-linked drifts, but a
  within-trial decoder on 120 s windows works, section 7).
- The 80 wavs: each used 8-10 times across the 360 trials; talker pairs include same-gender pairs (s1, s4: f1/f2;
  s9, s12: m1/m2). Attended talker counts: m1 100, f1 90, f2 90, m2 80.
- **The four trials the authors drop (s13 t16, s14 t13, s16 t4, s17 t18) are exactly the four ordered (left, right)
  file pairs that repeat an earlier subject's trial** (s2 t16 = s13 t16, s3 t13 = s14 t13, s6 t4 = s16 t4, s7 t18 =
  s17 t18; checked in `group1.xlsx`, `R/scripts/xu2026/checks.py`). The EEG and audio of those trials are shipped;
  excluding them is the authors' choice for BASE/AAD generalisation, not a data error. Proposal: keep them, flag them
  in the trial metadata (`duplicate_pair_of`).
- Behaviour: multiple-choice questions after each trial (README); the answers and the questions are not shipped.
- No sound-pressure level, earphone model, or trial-order/presentation script is documented.

## 4. Speech features available
- Raw audio of every stream that was played (clean, one talker per ear, no mixture file is needed: the two ears carry
  one clean talker each, per README "dichotic listening"). 48 kHz mono PCM16, 120.000 s. No transcripts, no envelopes, no
  word/phoneme annotations (Mandarin; a forced aligner would be needed for annotations).
- Whether any filtering (HRTF, room) was applied at playback: none described; the wavs are the dry streams.

## 5. Neural data
- Scalp EEG, Neuroscan SynAmps (Curry 8 `.cdt`), **1000 Hz**, 69 columns:
  - 64 scalp channels (Quik-Cap 64, 10-10 style): FP1 FPZ FP2 AF3 AF4 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCZ
    FC2 FC4 FC6 FT8 T7 C5 C3 C1 CZ C2 C4 C6 T8 M1 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 M2 P7 P5 P3 P1 PZ P2 P4 P6 P8 PO7
    PO5 PO3 POZ PO4 PO6 PO8 CB1 O1 OZ O2 CB2 (M1/M2 mastoids and CB1/CB2 inferior occipital are inside the 64);
  - HEO, VEO (EOG), EKG, EMG: MNE types them `misc`; amplitudes (raw std 263-2239 uV, means -6 to +25 mV) are
    DC-coupled, unreferenced-looking auxiliaries; EKG/EMG content not inspected beyond amplitude;
  - `Trigger` (stim channel, section 6).
- **Units as shipped: uV** (`DataUnit = uV`; verified from amplitudes: after a 1-9 Hz band-pass the scalp channels
  have a median std of 5-6 uV, as expected for EEG; MNE returns V after x 1e-6). Raw values carry per-channel DC offsets of
  ~3-37 mV (DC-coupled) and slow drifts (raw std 34-583 uV): a high-pass (>= 0.1 Hz, we used 1 Hz for the check) is
  needed before use.
- **Reference: not recorded in the header.** From the data: CPZ has a std of 0.27 uV after a 1-9 Hz band-pass in
  s2, s13 and s1 (all other channels 3-35 uV; s2 CZ is also ~0.27 uV, a bad channel), i.e. the hardware reference
  sits at/next to CPz (Neuroscan Quik-Cap reference between CZ and CPZ). Inferred, not documented. Record as
  "reference near CPz (inferred), CPZ is a flat channel; re-reference offline to the average".
- Bads (crude std rule > 3 x median after 1-9 Hz, three subjects): FP1/FPZ/FP2 (and AF3 in s13) are noisy in
  all three, probably eye artefacts rather than dead; s2 CZ flat. A proper per-subject bad-channel list is a standardiser
  task (flat: CPZ always).
- Digitisation: `.dpa` `SENSORS` list = a cap template (64 x/y/z in mm, identical md5 for all 18 subjects) + MNE builds
  67 dig points (64 + nasion/LPA/RPA from the header). Not individually digitised: use as template positions
  (`dig_kind = template`).
- Recording date/time: Curry header start 2024-10-14 ... 2024-12-18 (one session per subject); MNE `meas_date` is
  filled from it (UTC offset 0 in the header: local time, no real timezone info).
- Authors' own preprocessing (not shipped): resample 128 Hz, FIR 0.1-45 Hz, ICA (extended runica + ICLabel, reject
  muscle/eye/channel noise > 0.7 per trial), average reference. Our standardised files will be the raw 1 kHz data.
- Size of the standardised release: cut into 20 x 120 s trials (+ pads), 68 channels float32 at 1 kHz ~ 0.65 GB per
  subject, ~11.7 GB for 18 subjects (before any downsampling; the raw recordings are 15.4 GB).

## 6. Alignment
- **Triggers** (stim channel `Trigger`, also the `.ceo`/`.cef` event lists; `read_raw_curry` annotations are the `.ceo`
  rows): a pulse of 7-8 samples (~8 ms) on top of a 65280 (0xFF00) baseline; value 65280 + k marks the **start of trial
  k (k = 1..20)**, consistent with the authors' epoching `[0 120]` s around marker `"k"`. The `Trigger` channel
  samples and the `.ceo` positions are identical for s2 and s13 (all 20 events), and for s1 after subtracting
  1 408 800 (below). Extra `.ceo` markers: s1 `800000/800001` pairs (system start/stop events of the aborted first
  attempt), s15-s18 one `700010` after trial 20 (end-of-session marker, positions 3 147 500, 3 454 500, 3 061 900,
  3 739 100). Not checked on the Trigger channel for s3-s18 (only s1, s2, s13 were extracted).
- **Hardware or software: unknown/inferred.** The pulse reaches the amplifier digital input (hardware line into the
  recording), but nothing documents what sends it (presumably the stimulus program through a parallel/USB trigger box at the
  call to play the wavs, i.e. a software-timed pulse), nor the earphone path latency. No paper section available
  (PDF not found).
- **s1**: the `.ceo` lists a first attempt (trials 1-5 at samples 126 262 .. 808 701), three `800000/800001` pairs
  (1 394 700-1 408 801) and the full run (trials 1-20 at 1 488 797 .. 4 266 587 + 1). The shipped `s1.cdt` has
  exactly **1 408 800 samples (1408.8 s) removed from its start** (4 541 500 - 3 132 700 = 1 408 800 = the last
  `800000` event): the pulses on the file's Trigger channel sit at the `.ceo` positions - 1 408 800 (trial 1 at 79 997,
  trial 20 at 2 857 787). So the aborted 5-trial attempt is **not in the data**, the header and `.ceo` are stale (from the
  original file) and **an MNE-based reader must not trust s1's `NumSamples`/events**. Adaptor: read all subjects
  with a small own reader (`np.memmap('<f4', (file_bytes/276, 69))`, `.dpa` only for labels and calibration) and take
  events from the Trigger channel (not from `.ceo`). Risk: the authors' `test.m` was run on the original long s1
  file where `pop_epoch(.., {'1'..})` finds markers 1-5 twice and `EEG_epochs.data(:,:,1)` would take the aborted attempt
  (not verified; relevant only to their processed `.mat`).
- **Timing the trial start**: trial k starts at the trigger sample (1 kHz, 1 ms resolution, 7-8 sample pulse; use the
  rising edge). Spacing between consecutive triggers 129-200 s (median 133-173 s, i.e. 120 s trial + questions);
  longer breaks: s4 one gap of 853 s, s18 one gap of 424 s. Time between the last trigger and the end of the file
  (>= 136 s for s2) shows every trial is fully recorded; stimulus 120.000 s, so the EEG for each trial is the 120.000 s
  after the pulse (+ the lead-in/out as needed).
- **No audio copy, no stimtrack, no end marker**: the channel list has no sound channel (HEO/VEO/EKG/EMG are
  physiological). So hardware-verified onset and clock drift are **not measurable**; only the 1 ms trigger and the brain
  response are available. Drift: sound card vs amplifier drift over a 120 s trial would be ~6 ms per 50 ppm; not
  corrected, not measurable; negligible for <= 8 Hz analyses.
- **Proposed alignment**: trial k of subject s = EEG samples `[trig_k, trig_k + 120 s)` with `stimulus = [left_wav,
  right_wav]` placed at offset 0 (the wav includes 0-0.37 s leading silence, which is part of the stimulus); attended
  stream from `group1.xlsx` (`L`/`R`); no onset or drift correction (none can be derived from hardware); the
  brain-based check below goes into `provenance` only. Per-session offset estimate for later (not applied): see
  section 7 (0 +- ~50 ms).
- **Insert-earphone latency**: unknown (earphones are named in the README only as "earphones").

## 7. Cross-subject checks and sanity TRF
Duration check across subjects: not possible for the trigger-derived durations (one pulse per trial, no end pulse; all
audio are exactly 120.000 s and the EEG after each trigger is >= 120 s for every trial). The only timing structure is
the inter-trigger interval (129-200 s typical, two long breaks), dominated by the questions.

Sanity check on 3 subjects (s2, s13, s1; `R/scripts/xu2026/trf.py`, `fwd.py`; 4 threads): raw EEG 1 kHz ->
zero-phase Butterworth 1-9 Hz, resample 64 Hz, average reference, PCA to 24 components; audio envelope = |Hilbert| at 48 kHz,
resampled to 64 Hz, 1-9 Hz. Trial cut `[trigger, trigger + 120 s)`.
- **Leave-one-trial-out backward decoder** (EEG lags 0-250 ms -> attended envelope; ridge): attended r at 0 shift = 0.116
  (s2), 0.094 (s13), 0.077 (s1) vs unattended 0.016, 0.008, 0.040; **attended > unattended in 20/20, 19/20, 16/20 trials**
  (120 s windows; attended side L: 100 %/90 %/90 %, R: 100 %/100 %/70 %). This verifies, independently of the sheet,
  the trial -> stimulus mapping, the left/right mapping and the attended labels for these subjects.
- **Audio shift scan** (shift the envelope by -1000...+1500 ms in 15.6 ms steps, retrain, same decoder): the attended
  r curve peaks at **+47 ms (s2), -31 ms (s13), 0 ms (s1)** (broad peak, FWHM ~600 ms; figure
  `R/xu2026/xu2026_trf_check.png`, top row), i.e. the trigger is the sound onset within ~+-50 ms. The resolution of
  this check is coarse (decoder window, 1-9 Hz), per-trial peaks are scattered (-266...+312 ms, a few outliers at +1 s in
  s13 t1 and s1 t3/t16). Not a precise offset: 0 +- 50 ms as a plausibility statement only.
- **Forward TRF** (attended and unattended envelopes jointly, ridge; GFP over the 64 channels, lags -200 to 690 ms;
  `R/xu2026/xu2026_fwd_trf.png`): s2 and s13 attended peak at 125 ms (N1/P2-like), with no comparable activity at negative
  lags (mean GFP < -50 ms 0.0005 and 0.0004 vs 0.0008 and 0.0007 at 50-400 ms); s1 is much weaker (attended peaks at
  ~80 and 340 ms, below the unattended one in this fit: s1 is also the weakest decoder subject, 80 %).
- Not done: all 18 subjects, 30-250 Hz tiers (the 1 kHz data allow it; the 1-9 Hz check cannot give a ms-level
  offset), drift (no audio copy), the validator's low tier. s3-s18 not extracted (only the `.ceo`/`.dpa` read for all 18).

## 8. Overlap with existing datasets
None found. Different lab, stimuli, hardware and paradigm from the other Chinese AAD sets in the campaign:
li2022 (ESAA, SCUT: 17 subjects, BrainVision 65 ch, 32 stories trials with HRTF), lin2024 (20 subjects, BrainAmp, HSK stories,
no audio), zhang2023/zhang2025 (NJU), pkueeg2025 (Neuroscan 1 kHz but PKU, 25 subjects, 50 stories), yan2024/2025 (Zenodo,
four-talker). xu2026's four talkers read Xinwen Lianbo news; no campaign notes mention these stimuli. Participants: the
paper authors' lab (USTC), nothing shared with campaign datasets known. No content-hash check was run (nothing to
compare against: no other dataset ships these wavs).

## 9. Alignment grade (provisional): `medium`
Triggers are recorded by the amplifier (hardware line, 1 ms), the source/latency of the pulse relative to the sound
is not documented and there is no audio copy, so no `good`. Shipped timing kept; sanity TRF: attended 125 ms peak,
nothing at negative lags in two of three subjects, decoder shift scan 0 +- 50 ms. Upgrade/downgrade after the
validator's low tier on all 18 (poor if a systematic offset > 100 ms appears). Evidence line: "trigger on the
amplifier Trigger channel, attended-envelope decoder peaks at -31...+47 ms audio shift in 3 subjects; no stimtrack".

## 10. Open questions
1. **Standardise as raw 1 kHz** (68 channels: 64 EEG + HEO/VEO as EOG, EKG as ECG, EMG as misc), cut per trial, even
   though the README/record advertise the 128 Hz ICA data? (those are not shipped). OK?
2. **Keep the four authors-excluded trials** (duplicate ordered pairs) in the standardised data with a flag? (proposed yes)
3. **s1 reading**: shipped `.cdt` is cut at the start (1 408.8 s) but header/events are stale; use an own memmap reader and the
   Trigger channel for all subjects (proposed). The aborted 5-trial attempt is lost.
4. Whether to ask the authors (user decision, no Zenodo contact made): trigger hardware and the earphone latency, reference
   electrode, sound level, trial order (the table order is ASCII-sorted: only the EEG check supports it) and the
   questionnaire answers.
5. Reference: store `reference = "CPz (inferred; hardware)"` and keep CPZ as a flat bad channel, or leave "unknown"?
6. The attended side is confounded with trial parity (L on odd trials). Document in the README; no action.
7. Stimulus naming for the sink: one stimulus per wav (`f1_10`, ...), 80 files, each reused across subjects; talker id
   and ear per trial in the trial metadata.
8. The record says Neuroscan and 8196 Hz, the files say Neuroscan SynAmps at 1000 Hz: dataset.json should carry 1000 Hz.

## Decisions (user, 2026-11-29)
The explorer's defaults: raw 1 kHz data (1), keep and flag the four excluded trials (2), own reader + Trigger channel
for every subject (3), no contact with the authors (4), reference "CPz (inferred)" with CPz as a bad channel (5;
corrected below: s3), document the parity confound (6), one stimulus per wav (7), 1000 Hz (8). No onset or drift
correction; template positions.

## Adaptor (2026-11-29)
`adaptor.py` (`Xu2026Adaptor`, no options), reads the unzipped `USTCdataset.zip` (`EEG/`, `Audio/`, `group1.xlsx` at
the download root; locally `R/xu2026/download/extracted/`). Synthetic tests: `tests/test_datasets/test_newds_xu2026.py`.
- **Trial table.** `group1.xlsx` rows in order, 20 per subject; trial k = the row's listing number (checked equal to
  the row position for all 360 rows) = trigger code k. Left wav `<A>_<i>`, right wav `<B>_<j>`; attended from `L`/`R`.
  The duplicate (left, right) pairs are computed from the table and must equal the authors' four exclusions
  (`AUTHORS_EXCLUDED`), else the adaptor raises; those trials carry factor `authors_excluded = True` and provenance
  `duplicate_pair_of` (e.g. "s2 trial 16").
- **Reader.** `np.memmap('<f4', (bytes / 276, 69))` for every subject; the `.dpa` is used only to check the format
  (INTEL, SAMP, 69 channels, 1000 Hz, DataUnit uV, scale 1, offset 0, the 69 labels) and for the recording date.
  Trial starts: rising edges of the Trigger channel's low byte (`iohelpers.status_edges`, mask 0xFF), which must be
  0xFF00 + 1..20, once each, in time order (true for all 18 subjects; pulses 7-10 samples). The `.ceo` is not used
  (stale for s1; the Trigger channel of every subject holds only the values 0xFF00 and 0xFF00 + 1..20, so the
  s15-s18 700010 markers are not on it). EEG = [trigger, trigger + 120 000
  samples) via `clock.resample_on_audio_clock` (integer positions: copied, no interpolation; `strict`: a trial past
  the end raises; every recording has >= 132 s after trigger 20). uV -> V.
- **Channels.** 64 cap channels in 10-10 case (`Fp1`, `CPz`, ...; `CB1`/`CB2` kept) as `eeg`, `M1`/`M2` as `misc`,
  `HEO`/`VEO` -> `HEOG`/`VEOG` (`eog`), `EKG` (`ecg`), `EMG` (`emg`); the Trigger channel is dropped. Positions:
  `standard_1005` template (none for CB1/CB2). The `.dpa` SENSORS list is a cap template in a Curry frame without
  fiducials (x left, y posterior); MNE 1.9 `read_raw_curry` takes it as head coordinates unchanged (e.g. Fpz at y =
  -109 mm), so it is not used.
- **Bad channels / reference (all 18 subjects scanned, `R/scripts/xu2026/scan_std.py`, `scan_std.jsonl`):** 1-9 Hz
  SD of each channel over the 20 trials; median over the 64 cap channels 3.2-9.1 uV. Channels below 0.2 x the median:
  CPz in 17 subjects (0.04-0.18 x), **not in s3** (CPz 2.0 uV = 0.45 x; s3's minimum is still at CP2/CPz/Cz, 1.6-2.5
  uV); Cz in s2, s8, s9, s11, s14 (0.07-0.17 x); EMG in s12 (0.45 uV, disconnected). These are `BADS`. Next lowest:
  CP1/CP2 in s11 and CP2 in s8 at 0.26-0.29 x (kept). So the reference electrode sits next to CPz (Quik-Cap REF
  between Cz and CPz), CPz is near-flat but not zero; the provenance says "next to CPz (inferred ...)", not "CPz flat
  in all subjects". Frontal channels at 4-7 x the median in 12 subjects (eye artefacts) are not marked.
- **Provenance:** `alignment_method = onset_only` (one start pulse per trial, no drift estimate), `trigger_type`
  unknown (amplifier Trigger channel; sender and latency undocumented), `drift_ppm`/`jitter_ms` null,
  `validation_tier` null; participant, left/right wav, attended side and talker, `authors_excluded`,
  `duplicate_pair_of`, `trigger_code`, `trigger_sample`, `recording_date` (header date; s1's is the original
  recording's), `file_note` (s1), reference, units, positions, amplifier, external sensors, bads source.
- **Drift: not measurable.** One pulse per trial and no end marker or audio copy, so the cross-subject duration fit
  (docs/ALIGNMENT.md) has nothing to fit; not corrected (50 ppm would be 6 ms over 120 s).
- **Size.** 18 x 20 x 120 s = 12.0 h (11.87 h without the excluded four); 0.667 h per participant (all equal).
