# xu2026: USTC dichotic Mandarin two-talker auditory attention (EEG)

EEG of 18 listeners (s1-s18) attending one of two Mandarin news readers (CCTV Xinwen Lianbo scripts), one talker per
ear over earphones (dichotic). Four talkers (two female `f1`/`f2`, two male `m1`/`m2`), 20 segments of 120 s each;
each listener has one fixed talker pair, fixed to the ears for the whole session, and hears 20 trials of 120 s.
Multiple-choice questions followed each trial (the answers are not shipped).

- **Source:** Zenodo record 18366436 (registry entry `xu2026`): `USTCdataset.zip` (14.9 GB; raw EEG, 80 stimulus
  wavs, the trial table `group1.xlsx`, a README and the authors' MATLAB preprocessing). The authors' code zip
  (`BASE_AAD_code.zip`) is not needed. The adaptor reads the unzipped layout (`EEG/`, `Audio/`, `group1.xlsx`).
- **Licence: CC-BY-4.0.**
- **Paper:** Xu Q, Zhang J, Sun M, Liang H, Li X, Zhang Y, Ling Z (2026). Analysis of Brain-Assisted Speech
  Enhancement Models Incorporating Auditory Attention Decoding. IEEE/ACM TASLP 34:3073-3086. No public PDF found.

## Size
**18 participants x 0.667 h = 12.0 h** (360 trials of 120 s). Without the four trials the authors exclude
(below): 356 trials, 11.87 h. Conditions by attended side: `competing-fL-dichotic` and `competing-fR-dichotic`,
10 trials each per participant. The standardised output is ~12 GB.

## What is provided
- **EEG: raw, continuous, DC-coupled**, Neuroscan SynAmps (Curry 8, Quik-Cap 64) at **1000 Hz** (native), in V.
  The README and the Zenodo record describe 128 Hz ICA-cleaned data and 8196 Hz / 44.1 kHz rates: what is shipped
  is the raw 1 kHz recording and 48 kHz wavs. **High-pass before use**: channels carry DC offsets of several mV and
  slow drifts.
  - **Channels:** 62 scalp channels plus `CB1`/`CB2` (inferior occipital) as `eeg` (10-10 case, e.g. `Fp1`,
    `CPz`); mastoids `M1`/`M2` as `misc`; `HEOG`, `VEOG` (`eog`), `EKG` (`ecg`), `EMG` (`emg`). The Trigger
    channel is dropped (its pulse is the trial start).
  - **Reference: next to CPz, inferred** (not in the header): the smallest amplitudes are at CPz/Cz/CP2 in every
    subject, and CPz is near-flat in all but s3. Re-reference offline (e.g. to the average).
  - **Positions:** template (`standard_1005`; CB1/CB2 have none). The headers carry a cap template in an
    undocumented frame, not an individual digitisation.
  - **Bad channels** (near-flat, next to the reference): CPz in every subject but s3; Cz in s2, s8, s9, s11 and
    s14; the disconnected EMG of s12. `raw.pick("eeg")` keeps bads.
    Frontal channels carry eye artefacts in several subjects.
- **Stimuli** per trial (48 kHz mono, 120.000 s, as shipped): the left-ear and the right-ear clean talker, named by
  wav (`f1_10`, ...; 80 files, each heard by several subjects); the attended one is flagged. The wavs include
  0-0.37 s leading silence. No transcripts or alignments.
- **Trials and conditions:** trial k = row k of the subject's block in `group1.xlsx` = trigger code k (one session).
  The table's file names give the left and the right wav. Condition `competing-f{L,R}-dichotic` by the attended
  side; factors `attend_side`, `attend_talker` (talker id), `n_talkers`, `spatialisation` and `authors_excluded`.
- **Trial metadata** (`raw.info["description"]`, JSON): participant, left/right wav, attended side and talker,
  `authors_excluded`, `duplicate_pair_of`, `trigger_code`, `trigger_sample`, recording date, reference, amplifier.

## Caveats
- **Attended side, attended talker and trial parity are confounded**: every subject attends the left ear on odd
  trials and the right ear on even trials, with the same talker on each ear for the whole session. A decoder could in
  principle exploit slow, parity-linked differences; evaluate within trials or across subjects with care.
- **Four trials the authors exclude are kept**, flagged `authors_excluded` (factor) with `duplicate_pair_of`: s13
  trial 16, s14 trial 13, s16 trial 4 and s17 trial 18 repeat the (left, right) wav pair of an earlier subject's trial
  (s2 t16, s3 t13, s6 t4, s7 t18). Their data are fine; drop them to reproduce the authors' splits.
- **s1:** the shipped `s1.cdt` lacks the first 1408.8 s of the original recording (an aborted first attempt); its
  header and event file are stale. The adaptor reads all recordings with its own reader and takes the trial starts
  from the Trigger channel, so this does not affect the trials. MNE's `read_raw_curry` reads past the end of s1.

## Alignment
- **Onset: the trigger pulse** (code 0xFF00 + k on the amplifier's Trigger channel, 1 ms resolution), with no
  correction (`alignment_method = onset_only`, `trigger_type` unknown). What sends the pulse and the latency from
  pulse to sound (sound card, earphones) are undocumented; there is no audio copy, so neither onset nor clock drift
  can be measured from hardware. Drift over a 120 s trial is ~6 ms per 50 ppm (not corrected).
- **Brain check (not applied):** an envelope decoder's audio-shift scan peaks at -31 to +47 ms in three subjects
  (0 +- 50 ms; coarse, 1-9 Hz), and forward TRFs peak at ~125 ms with nothing at negative lags.
- **Grade: `medium` (provisional)**: trigger of unknown origin, shipped timing kept; to be confirmed by the
  validator on all subjects.
