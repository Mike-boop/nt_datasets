# losorelli2017: NMED-T (Naturalistic Music EEG Dataset), Stanford Digital Repository

Explored on 2026-11-28 from the repository listing (`https://purl.stanford.edu/jn859kj8079.json`, read with the
new `sdr` download source) and the README PDF; **no data downloaded, no adaptor** (open question 1). Status: waiting
for the user's decision.

## 1. Source
- Stanford Digital Repository, druid `jn859kj8079` (https://purl.stanford.edu/jn859kj8079), CC BY (README).
  Download entry `losorelli2017` in `dataset.json` (source `sdr`: public cocina JSON listing, files from
  `stacks.stanford.edu`, md5 checksums).
- Losorelli S, Nguyen DT, Dmochowski JP, Kaneshiro B (2017). NMED-T: A tempo-focused dataset of cortical and behavioral responses to naturalistic music. Proc. 18th ISMIR, Suzhou (`data_campaign/papers/losorelli2017.pdf`). Dataset: Losorelli et al. (2017), Naturalistic Music EEG Dataset - Tempo (NMED-T), Stanford Digital Repository.
- Same lab and recording setup as the other NMED datasets (Kaneshiro; losorelli2017 NMED-T, kaneshiro2020 NMED-H,
  dauer2021 NMED-M, kaneshiro2024 NMED-E): one adaptor base would serve all four.

## 2. Layout
- 55 files, 39.7 GB: `PP_R_raw.mat` (40 raw recordings, 2 per participant, 0.75-0.86 GB each), `songSS_Imputed.mat` (10 cleaned files aggregated per song, 0.66-0.72 GB), `behavioralRatings.mat`, `participantInfo.mat`, `TapIt.zip` (tapping), `Code.zip` (MATLAB), `NMED-T_README.pdf`.

## 3. Stimulus <-> trial mapping
- 20 participants (raw numbering 2-23 without 1, 18, 22; README table maps raw to clean index), each heard 10 full-length songs once, split over two recordings (`_1`, `_2`), then tapped along in a separate listen (TapIt). Songs (trigger, title, artist, length): 21 First Fires (Bonobo) 4:38; 22 Oino (LA Priest) 4:31; 23 Tiptoes (Daedelus) 4:36; 24 Careless Love (Croquet Club) 4:54; 25 Lebanese Blonde (Thievery Corporation) 4:49; 26 Canopée (Polo & Pan) 4:36; 27 Doing Yoga (Kazy Lambist) 4:52; 28 Until the Sun Needs to Rise (Rüfüs du Sol) 4:52; 29 Silent Shout (The Knife) 4:54; 30 The Last Thing You Should Do (David Bowie) 4:58. Total ~48 min of music per participant: ~16 h of listening.

## 4. Stimulus features
- **No audio.** README: "Stimulus audio is not published, but metadata links are provided" (commercial tracks). No envelopes or beat annotations in the release (tempo values in the paper).

## 5. Neural data
- EGI GES 300, 128-channel HydroCel net, raw `X` probably has 129 rows (electrode 129 = the vertex reference, all zeros, as the NMED-E/M READMEs document; check), cleaned files 125, 1 kHz, vertex (Cz) reference, raw continuous (`X`, `fs`, `DIN_1`). Units to be checked on data (EGI exports usually µV). Positions: GSN-HydroCel-129 template (README points to EEGLAB's map).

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
   adaptor reads them from a local path (`get_path("CNSP_NMEDT_AUDIO_DIR")`, like CNSP_CGN_DIR), rebuilding the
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
