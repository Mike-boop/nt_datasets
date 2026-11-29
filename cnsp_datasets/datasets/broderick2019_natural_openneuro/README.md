# broderick2019_natural_openneuro: natural speech, "The Old Man and the Sea" (EEG, OpenNeuro release)

EEG of 19 listeners who heard 20 consecutive ~3-min segments of an audiobook of Hemingway's "The Old Man and the
Sea" (one American male narrator). It is the same experiment as `broderick2019_natural` (Dryad, 128 Hz, envelopes
only), re-released at the native 512 Hz with the audio and word/phone alignments.

- **Source:** OpenNeuro ds004408 v1.0.8, doi:10.18112/openneuro.ds004408.v1.0.8 (registry entry
  `broderick2019_natural_openneuro`), BIDS, ~16 GB.
- **Licence:** CC0.
- **Papers:** Di Liberto GM, O'Sullivan JA, Lalor EC (2015). Low-frequency cortical entrainment to speech reflects
  phoneme-level processing. *Curr Biol* 25:2457-2465. Broderick MP, Anderson AJ, Di Liberto GM, Crosse MJ, Lalor EC
  (2018). Electrophysiological correlates of semantic dissimilarity reflect the comprehension of natural, narrative
  speech. *Curr Biol* 28:803-809.
- **Code (authors):** none shared.

## Size
**19 participants x 1.01 h = 19.2 h**, the same 20 segments (165-202 s) for everyone, one condition (`natural`,
task `speech_in_quiet`). Standardised output ~19 GB.

## What is provided
- **EEG:** BioSemi ActiveTwo, 128 scalp channels A1..D32 (biosemi128 template positions), **512 Hz native, stored
  at 512 Hz**, unfiltered and unreferenced (CMS/DRL: re-reference before analysis). No mastoids, EOG,
  trigger or audio channels in this release.
  - **Units:** the files hold microvolts labelled as volts (a pybv export of µV data); the adaptor scales by 1e-6
    to volts. Inferred from the amplitudes (average-reference 1-40 Hz SD ~6 µV, as in the Dryad release).
- **Bad channels:** as marked per run in the release's `channels.tsv`, listed in `info['bads']` (they vary
  between runs of a subject). `raw.pick("eeg")` keeps bads; exclude them yourself.
- **Stimuli:** per run, `audioNN` = the wav as shipped (44.1 kHz stereo, L and R near-identical) and a TextGrid
  with tiers `words` and `phones` (Prosodylab-Aligner, checked by eye; labels as shipped: upper-case words,
  ARPAbet phones, `sp`/`sil` pauses).
- **Subjects:** the release's labels sub-001..019. They are **not** the Dryad Subject1..19 numbers (e.g. sub-016 =
  Dryad Subject1, sub-002 = Subject2; see `notes.md`).

## Alignment
- **Onset:** each recording starts at its segment's onset (README); the EEG is cut to the wav duration from sample
  0. The recordings run 1.4-300 s past the audio; the excess is dropped. How the authors cut the recordings
  (trigger source) is not documented. No drift correction (not estimable).
- **Alignment grade: medium.** Shipped onsets, trigger unknown; validated: 0.5-8 Hz TRF peak at 172 ms, 30-60 Hz
  peaks at 27/38 ms with nothing at negative lags, and per-run onset scans at 0 +- 16 ms.

## Download and adaptor options
- `download_dataset("broderick2019_natural_openneuro", <dir>)` (no credentials needed).
- `Broderick2019NaturalOpenneuroAdaptor(download_dir, subjects=None)`; `subjects` selects subjects (e.g. `[1, 2]`).
- The same wavs serve as the (time-reversed) audio of the Dryad reverse-speech trials:
  `broderick2019_natural` option `audio_dir` (registry `broderick2019_natural_audio`).

## Validation
**mlr tier, all 19 subjects** (380 trials), average reference over good channels (bads merged per subject):
- **low (0.5-8 Hz):** mean r 0.041 (median 0.045), 17/19 subjects significant, TRF peak 172 ms.
- **mlr (30-60 Hz):** SNR 1.53, p 0.010, 12/19 subjects; peaks at 27 and 38 ms, flat at negative lags.
- **brainstem (30-230 Hz):** nominal pass only (SNR 1.41, p 0.010, 7/19 subjects): the response is the
  middle-latency complex at 15-35 ms, with no wave V. Recorded tier: `mlr`.

**Suitable for** low-frequency and middle-latency responses to continuous natural speech, phoneme- and word-level
analyses (phone TextGrids). **Not suitable for** brainstem analyses (512 Hz).

## Caveats
- **sub-001 and sub-015 show no speech response** (r ~0, also at any constant offset within +-20 s); every Dryad
  subject responds. They may be broken in this release. Kept as shipped; consider excluding them.
- Units are mislabelled upstream (µV stored as V); handled by the adaptor.
- `participants.tsv` has no demographics; `stimuli/results.txt` (per-word values, probably semantic
  dissimilarity) is not used.

Details: `notes.md`.
