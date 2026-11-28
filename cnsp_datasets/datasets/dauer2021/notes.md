# dauer2021: NMED-M (Naturalistic Music EEG Dataset), Stanford Digital Repository

Explored on 2026-11-28 from the repository listing (`https://purl.stanford.edu/kt396gb0630.json`, read with the
new `sdr` download source) and the README PDF; **no data downloaded, no adaptor** (open question 1). Status: waiting
for the user's decision.

## 1. Source
- Stanford Digital Repository, druid `kt396gb0630` (https://purl.stanford.edu/kt396gb0630), CC BY (README).
  Download entry `dauer2021` in `dataset.json` (source `sdr`: public cocina JSON listing, files from
  `stacks.stanford.edu`, md5 checksums).
- Dauer T, Nguyen DT, Gang N, Dmochowski JP, Berger J, Kaneshiro B (2021). Inter-subject correlation while listening to minimalist music: a study of electrophysiological and behavioral responses to Steve Reich's Piano Phase. Front Neurosci 15:702067 (`data_campaign/papers/dauer2021.pdf`). Dataset: NMED-M v1.0.0, Stanford Digital Repository.
- Same lab and recording setup as the other NMED datasets (Kaneshiro; losorelli2017 NMED-T, kaneshiro2020 NMED-H,
  dauer2021 NMED-M, kaneshiro2024 NMED-E): one adaptor base would serve all four.

## 2. Layout
- 41 files, 34.4 GB: `RawEEG_S01..S30.mat` (0.91-1.06 GB each), `CleanEEG_stim21..25.mat` (1.09 GB each, 125 Hz, aggregated), `RawCB_All.zip` / `CleanCB_All.mat` (continuous behaviour), `CleanRatings_All.csv`, `TremoloStimulus.wav` (26.9 MB), README.

## 3. Stimulus <-> trial mapping
- 30 participants, each heard 5 stimuli of 5:05 once (EEG epoched to 5 min): 21 Original (excerpt of Reich's Piano Phase, Tilles & Neimann (README spelling), album "Early Works", Double Edge), 22 Abrupt Change and 23 Segment Shuffle (derived from 21), 24 Remix (Matt Winn's Piano Phase, D*Note's Phased & Konfused Mix), 25 Tremolo (synthesised from the pitch content of 21). ~25 min per participant, ~12.7 h. README: stimulus 25 of S08 is missing from the recordings; S11's continuous recording was corrected by hand (README).

## 4. Stimulus features
- **Only `TremoloStimulus.wav` is published** (stimulus 25). 21 and 24 are on iTunes; 22/23 are derived from 21 by the authors (manipulation details in the paper, ask the authors for exact files).

## 5. Neural data
- EGI GES 300, 128-channel HydroCel net, raw `X` has 129 rows (129 = vertex reference, zeros; cleaned files keep 125), 1 kHz, vertex reference, raw continuous (`X`, `fs`, `DIN_1`).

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
   adaptor reads them from a local path (`get_path("CNSP_NMEDM_AUDIO_DIR")`, like CNSP_CGN_DIR), rebuilding the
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
