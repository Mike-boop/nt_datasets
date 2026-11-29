# etard2022: Etard, Ben Messaoud, Gaugain & Reichenbach (2022), bipolar EEG to music

## 1. Source
- Zenodo 4470135 "Bipolar EEG dataset - music" (v1.0.1, one `data.zip`, 6.7 GB), CC BY 4.0. Paper: Etard O,
  Ben Messaoud R, Gaugain G, Reichenbach T (2022). No evidence of attentional modulation of the neural response to
  the temporal fine structure of continuous musical pieces. J Cogn Neurosci 34(3):411-424, doi 10.1162/jocn_a_01811
  (`data_campaign/papers/etard2022.pdf`). Code: github.com/octaveEtard/EEGmusic2020 (read only, copy in
  `tmp/review/etard2022/code/`): loads the files below; the alignment itself is not in it.
- Same lab and hardware as etard2019 (actiCHamp + StimTrak).

## 2. Layout
- `EEGdata/raw/` is **empty** in this release (the record's description promises raw BrainVision files and the
  presentation order, `EBIPxx_EEGExpParam.mat`; neither is in the zip). EEG is shipped as EEGLAB files at 5 kHz:
  `EEGdata/processed/Fs-5000/noProc/EBIPxx/EBIPxx_<cond>_<part>.set/.fdt` ("simply aligned with the stimuli, but
  otherwise unprocessed") and the same high-passed at 130 Hz (`HP-130`, not used). 17 subjects x 24 files.
- Each noProc file: channels `Sound` (StimTrak), `EP1`, `EP2`; 6 s of EEG before `stimBegin` (always at 6.000 s) and
  ~4.46 s after `stimEnd`; events `S  1` / `S  2` (LPT triggers), `stimBegin`/`storyBegin`, `stimEnd`/`storyEnd`.
- Stimuli: `stimuli/processedInventions/invent_zv_1.25_PG_<part>.mat` (guitar and piano tracks, 44.1 kHz,
  RMS-normalised with the piano at 1.25 x, vibrato notes zeroed (`vibIdx`)); `noOnset30ms` variants; 5-kHz model
  features; `rawInventions/` and `inventionsMIDI/` (synthesised tracks without vibratos, MIDI; their numbering differs:
  raw 7, 8, 9 = parts 5, 6, 7). `behav/`: key presses per subject and file, vibrato times per invention.

## 3. Stimulus <-> trial mapping
- Conditions (file code): `fGs`/`fPs` = single instrument (SI) guitar/piano, the first half of the invention;
  `fGc`/`fPc` = competing instruments (CI), both lines, attend guitar/piano. Parts 2-7 = inventions (part 1 = training,
  no EEG). Each subject: 6 x fGs, fPs, fGc, fPc = 24 files. Trial number = 10 (fGs), 20 (fPs), 30 (fGc), 40 (fPc) +
  part (presentation order not shipped).
- Verified with the Sound channel (section 6): every SI file matches its instrument's track (first half), every CI
  file matches guitar + piano; durations stimEnd - stimBegin equal the stimulus length at 5 kHz exactly.

## 4. Stimuli (features)
- The played stimuli had 10 vibratos per line and invention (8 Hz warp of one note); the played waveforms are not
  shipped. Stored (as the authors' analysis features): `invention<k>_<guitar|piano>_zv` (track with the vibrato notes
  zeroed), `invention<k>_mixture_zv` = guitar + piano (role mixture; the CI waveform: w_g/RMS + 1.25 w_p/RMS),
  and for SI `invention<k>_<instrument>_zv_first_half` (ceil(n/2) samples). CI trials: mixture, attended and ignored
  instrument; SI: the one instrument (attended). Mono, 44.1 kHz, float.
- Vibrato segments: `vibIdx` in the .mat; a rebuilt played signal would need the authors' vibrato code (not
  published). Open question 2.

## 5. Neural data
- Two bipolar channels from two EP-PreAmps into an actiCHamp at 5 kHz: vertex - left mastoid and vertex - right
  mastoid (paper; which of EP1/EP2 is which is not documented); ground forehead. Units V (1-40 Hz SD ~ a few uV).
  No positions (bipolar). Stored at 1000 Hz (5 kHz is not kept: > 1024 Hz) with the `Sound` channel as misc (the
  stimtrack, so users can check the alignment). Original (bipolar) reference.

## 6. Alignment (hardware: StimTrak)
- `alignment/stimtrack.py` -> `alignment/stimtrack.csv`: per file, 10-s windows of the stimulus at 5 kHz
  cross-correlated with the Sound channel, Theil-Sen fit of lag vs time.
  - 377/408 files: Sound onset at stimBegin **-1.02 +- 0.06 ms** (range -1.17..-0.91): the authors put stimBegin 1 ms
    after the sound, i.e. they shifted the EEG for the ER-3C tube delay (paper: "1-msec delay ... compensated").
    Window-lag SD within a file 0.01 ms; window peak r median 0.96.
  - Drift 0.76 +- 0.69 ppm (max 2.5 ppm, i.e. <= 0.3 ms over a 110-s trial); subjects EBIP13-17 ~1.7 ppm, the others
    0.1-0.6 ppm. Applied (hardware-derived), folded into the 5 kHz -> 1 kHz resample.
  - The S 1 trigger precedes the Sound onset by 0.09 +- 0.14 ms (377 files): hardware trigger, verified.
  - 31 files have no stimulus on the Sound channel (white noise of ~16 uV): all 24 of EBIP12 and 7 of EBIP02
    (fGc 3, fGs 3/4, fPc 2/7, fPs 2/7). There stimBegin = S 1 + 1.0 ms, so the authors used the trigger + 1 ms;
    the adaptor uses S 1 + 0.094 ms (the median trigger-to-sound lead), no drift (`alignment_method` hw_trigger,
    jitter 0.14 ms).
- Default onset = the sound at the earphone input (StimTrak), without the 1 ms tube delay, as in the other datasets
  of the campaign (tube delays are not corrected elsewhere). `acoustic_onset=True` adds the 1 ms (the authors' onset).
- Trial = onset .. onset + stimulus length (the 6 s before and ~4.5 s after are dropped).
- Grade proposal: `good` (hardware StimTrak onsets and drift, verified; trigger-based files checked against the
  trigger-to-sound lead).

## 7. Data size
- 17 subjects x 0.491 h (identical stimuli for all): 8.35 h. Per condition per subject: SI 0.082 h each, CI 0.164 h
  each.

## 8. Validation (run-2 validator 3cf81a8, original bipolar reference, EP1+EP2, all 17 subjects)
Figures and json in `tmp/review/etard2022/run2/` (`validation/validation.png`; per selection
`validation_si/`, `validation_ci_{attended,ignored,mixture}/`; `r-attended-vs-r-ignored.png`;
`stimtrack_alignment.png` one level up).
| selection (stimulus) | low r (sig) | mlr SNR (p) | brainstem SNR (p, sig) | coherence 0.5-8 (sig) | tier |
|---|---|---|---|---|---|
| all trials (attended) | 0.071 (17/17) | 1.54 (0.01) | 2.28 (0.01, 12/17) | 0.083 (17/17) | brainstem |
| SI (instrument) | 0.122 (17/17) | 1.82 (0.01) | 1.72 (0.01, 7/17) | 0.138 (17/17) | brainstem |
| CI, attended track | 0.064 (15/17) | 1.20 (0.03) | 1.75 (0.01, 8/17) | 0.081 (11/17) | brainstem |
| CI, ignored track | 0.050 (13/17) | 1.36 (0.01) | 1.72 (0.01, 10/17) | 0.075 (10/17) | brainstem |
| CI, mixture | 0.068 (16/17) | 2.61 (0.01) | 2.52 (0.01, 13/17) | 0.081 (13/17) | brainstem |
- 30-250 Hz TRF: peaks at 4-7 ms, nothing at negative lags. 0.5-8 Hz TRF periodic (~125 ms, the note rate).
- Attended > ignored (0.5-8 Hz r, CI): 12/17 listeners, 0.064 vs 0.050, Wilcoxon p = 0.035.
- Offset vs accou2023: 30-250 Hz -16.5 ms [-18.2, -14.6] (16 subj); 0.5-8 Hz -8.9 [-34, +18]. The onsets are from
  the StimTrak, so the 30-250 Hz offset is the difference between the music (low-pitched guitar/piano) and speech
  brainstem responses, not a timing error.
- **Alignment grade: good** (StimTrak onsets and drift on 377/408 files; the other 31 from the hardware trigger,
  whose lead over the sound was measured on the 377; brainstem tier passed).

## 9. Open questions (recommended defaults)
1. Onset convention: earphone input (default) vs the authors' +1 ms (`acoustic_onset=True`).
2. Vibrato notes are zeroed in every stored track (the played versions are not shipped). Default: keep the authors'
   zv tracks; the alternative (filling the vibrato notes from the synthesised tracks without vibrato) would not be
   the played sound either.
3. The raw BrainVision files and the presentation order are missing from the release (upstream issue; the user may
   ask the authors).

## Upstream issues
- `EEGdata/raw/` is empty, although the record's description lists raw files and `EEGExpParam.mat`.
- EBIP12 (all files) and 7 EBIP02 files have no stimtrack signal.
