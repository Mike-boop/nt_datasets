# kaneshiro2020: NMED-H (Naturalistic Music EEG Dataset), Stanford Digital Repository

Explored on 2026-11-28 from the repository listing (`https://purl.stanford.edu/sd922db3535.json`, read with the
new `sdr` download source) and the README PDF; **no data downloaded, no adaptor** (open question 1). Status: waiting
for the user's decision.

## 1. Source
- Stanford Digital Repository, druid `sd922db3535` (https://purl.stanford.edu/sd922db3535), CC BY (README).
  Download entry `kaneshiro2020` in `dataset.json` (source `sdr`: public cocina JSON listing, files from
  `stacks.stanford.edu`, md5 checksums).
- Kaneshiro B, Nguyen DT, Norcia AM, Dmochowski JP, Berger J (2020). Natural music evokes correlated EEG responses reflecting temporal structure and beat. NeuroImage 214:116559 (`data_campaign/papers/kaneshiro2020.pdf`). Dataset: NMED-H v2.3.0, Stanford Digital Repository.
- Same lab and recording setup as the other NMED datasets (Kaneshiro; losorelli2017 NMED-T, kaneshiro2020 NMED-H,
  dauer2021 NMED-M, kaneshiro2024 NMED-E): one adaptor base would serve all four.

## 2. Layout
- 16 files, 21.9 GB: `RawEEG_individualRecordings_{1..4}.zip` (2.1 GB each, 12 participants each, 97 recordings), `CleanEEG_aggregatedByStimulus_{orig,meas,rev,phase}.zip` (3.1 GB each), `RCA_output.zip`, `rcaOut_orig.mat`, `S1_1_raw.mat`, `song21_a_Imputed.mat` (examples), `behaveStruct_{a,b}.mat`, `stimAssignment.mat`, README.

## 3. Stimulus <-> trial mapping
- 48 participants; 16 stimuli = 4 Hindi pop songs x 4 versions (intact, measure-shuffled, reversed, phase-scrambled), ~4.5 min each; 12 participants per stimulus, each participant heard their assigned stimuli twice (listens a/b): 24 trials per stimulus, 384 trials, ~28.8 h. `stimAssignment.mat` gives the assignment. Songs (iTunes album id; trims at 44.1 kHz, inclusive, mono = mean of the two channels): 1 "Ainvayi Ainvayi" (Salim Merchant & Sunidhi Chauhan) 23814-11761542; 2 "Daaru Desi" (Benny Dayal & Shalmali Kholgade) 43394-11754291; 3 "Haule Haule" (Sukhwinder Singh) 3528-11602710; 4 "Malang" (Siddharth Mahadevan & Shilpa Rao) 15579-12004236. The scrambled versions are derived from the trimmed intact versions (algorithms in the paper; not shipped).

## 4. Stimulus features
- **No audio.** Purchased from iTunes; the README gives album ids and exact trim points, so the intact stimuli could be rebuilt exactly from purchased files; the reversed version trivially; measure-shuffled and phase-scrambled need the authors' measure boundaries / random seeds (ask the authors).

## 5. Neural data
- EGI GES 300, 128-channel HydroCel net, raw files 129 rows incl. the zero vertex reference (check), cleaned 125. **Raw files are not raw**: filtered 0.3-50 Hz (Net Station zero-phase) and downsampled to 125 Hz (README); DIN onsets are still in 1 kHz samples (divide by 8). Vertex reference.

## 6. Alignment (from the README; not yet checked on data)
- Raw files store the EGI digital inputs in `DIN_1` (row 1 trigger codes, row 2 onset in samples at 1 kHz; the
  authors' `parseDIN.m` (Code.zip / README) only splits the cell array: port, don't run).
- Trigger 21-3x = trial onset sent by Presentation (software). Trigger **128 = a click on the second audio channel**
  routed to the EGI DIN, delivered 1 s into the audio and every 60 s after: a hardware time stamp of the sound card's
  output. Onset = first 128 after the trial trigger minus 1 s; the following 128s give the sound-card-vs-EEG drift
  over each trial (4-8 points per trial). This is the documented method (README).
- Proposed: onsets and drift from the 128 clicks (hardware, on by default, folded into one resample if the drift is
  measurable), grade `good` once checked against the audio (a TRF lag sweep, since no stimtrack of the music
  itself is recorded) — only if audio can be obtained.
- Insert-earphone/loudspeaker latency: see the paper (not in the README).

## 7. Cross-subject duration check
- Not done (no data downloaded).

## 8. Open questions (user)
1. **Stimulus audio is not published** (commercial recordings). Options: (a) the user buys the tracks and the
   adaptor reads them from a local path (`get_path("CNSP_NMEDH_AUDIO_DIR")`, like CNSP_CGN_DIR), rebuilding the
   played stimuli from the documented trims/manipulations where possible; (b) include the EEG with `stimulus=[]`
   (straetmans2021 precedent; tier `none`, useless for stimulus-response models); (c) keep it as `results_only` /
   `discarded` (lin2024 precedent). **Recommended: (c) for now, (a) if the user wants music data and can buy the
   audio** (the click triggers make the timing potentially `good`).
2. Download only after the decision (size above); nothing was downloaded on 2026-11-28 except the README.
3. Which EEG: raw continuous 1 kHz (vertex reference, unfiltered) rather than the cleaned, 125 Hz, aggregated
   files. [Raw.]

## Alignment grade
- `none` for now: no stimulus audio, so the alignment cannot be assessed. Expected `good` if the audio is obtained
  and the 128 clicks check out (hardware time stamps of the audio output).
