# kaneshiro2024: NMED-E (Naturalistic Music EEG Dataset), Stanford Digital Repository

Explored on 2026-11-28 from the repository listing (`https://purl.stanford.edu/pp371jh5722.json`, read with the
new `sdr` download source) and the README PDF; **no data downloaded, no adaptor** (open question 1). Status: waiting
for the user's decision.

## 1. Source
- Stanford Digital Repository, druid `pp371jh5722` (https://purl.stanford.edu/pp371jh5722), CC BY (README).
  Download entry `kaneshiro2024` in `dataset.json` (source `sdr`: public cocina JSON listing, files from
  `stacks.stanford.edu`, md5 checksums).
- Kaneshiro B, et al. (2024). Characterizing listener engagement with natural music using EEG and continuous behavioral responses (Elgar). Eur J Neurosci, doi:10.1111/ejn.16324 (`data_campaign/papers/kaneshiro2024.pdf`; check the exact title there). Dataset: NMED-E v3, Stanford Digital Repository.
- Same lab and recording setup as the other NMED datasets (Kaneshiro; losorelli2017 NMED-T, kaneshiro2020 NMED-H,
  dauer2021 NMED-M, kaneshiro2024 NMED-E): one adaptor base would serve all four.

## 2. Layout
- 33 files, 19.2 GB: `RawEEG_S01..S24.mat` (0.57-0.78 GB each), `CleanEEG_stim22/23.mat` (1.34 GB each) and baselines `CleanEEG_stim122/123.mat`, `RawPhysio.zip` (0.36 GB; physiological channels, check), `RawCB.zip` / `CleanCB_All.mat`, `CleanRatings_All.mat`, README.

## 3. Stimulus <-> trial mapping
- 24 participants (S14 EEG excluded by the authors for gross artefacts; 23 analysed), each heard two 480 s stimuli once in pseudo-random order, each preceded by 60 s of low-level pink noise (baselines 122/123): 22 = first movement of Elgar's Cello Concerto in E minor, Op. 85 (du Pré's 1965 recording, purchased), excerpt of 8 min; 23 = phase-scrambled control scaled by the original's amplitude envelope. Then continuous engagement ratings in a second listen. ~16 min per participant, ~6.4 h (6.1 h without S14).

## 4. Stimulus features
- **No audio** (commercial recording; the control is derived from it; ask the authors for the exact files).

## 5. Neural data
- EGI GES 300, 128-channel HydroCel net, raw `X` has 129 rows (129 = vertex reference, zeros; cleaned files keep 125), 1 kHz, vertex reference, raw continuous (`X`, `fs`, `DIN_1`); `RawPhysio.zip` probably holds peripheral signals (not opened).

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
   adaptor reads them from a local path (`get_path("CNSP_NMEDE_AUDIO_DIR")`, like CNSP_CGN_DIR), rebuilding the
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
