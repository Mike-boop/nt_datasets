# cantisani2019: MAD-EEG (Cantisani, Trégoat, Essid & Richard 2019)

## 1. Source
- Zenodo 4537751 (v of 2021), CC BY-SA 4.0. Paper: Cantisani G, Trégoat G, Essid S, Richard G (2019). MAD-EEG: an
  EEG dataset for decoding auditory attention to a target instrument in polyphonic music. SMM workshop
  (Interspeech satellite), doi 10.21437/SMM.2019-11, hal-02291882 (`data_campaign/papers/cantisani2019.pdf`).
- Files: `madeeg_raw.hdf5` + `madeeg_raw.yaml` (raw EEG + MNE info per subject), `madeeg_sequences_raw.yaml`
  (onsets), `stimuli.zip` (624 wavs), `madeeg_preprocessed.hdf5/.yaml` (not used, see 3), `behavioural_data.xlsx`
  (per subject only: age, musical background, fatigue; no per-stimulus attention ratings), a tutorial notebook (read,
  not run: it only shows how to open the files). No analysis code.

## 2. Layout
- Raw HDF5: one dataset per subject (`0001`-`0005`, `0007`-`0009`; no `0006`), 30 channels x samples at 256 Hz,
  float64, one continuous recording concatenated from 3-5 files (`concat_begin` in the yaml: [sample, file id]). The
  last ~30-250 samples before each join and at the end hold a fill value (2.26 mV); no trial touches them.
- `madeeg_sequences_raw.yaml`: subject -> sequence name -> event_id, `n_ech` (EEG sample of each repetition's onset),
  PC `timestamps`, `wav_files` (one wav per repetition).
- Stimuli: 44.1 kHz mono 16-bit wavs, 5-7 s: mixtures `<genre>_<piece>_<duo|trio>_<instruments>_<theme>_<mono|
  stereo_lcr>_<target>_<rep>.wav` and solos `<genre>_<piece>_solo_<instrument>_<theme>_mono_<rep>.wav`.

## 3. Stimulus <-> trial mapping
- 8 subjects x 78 sequences (0007: 53, as the paper says for "subject 5"), each sequence = one excerpt played 4 times
  in a row (~1.6 s gaps), 2396 repetitions. Trial = one repetition (trial number = presentation order within the
  subject, from `n_ech`), EEG cut at `n_ech` for the length of the played wav.
- Conditions: 14 solo sequences (training: one instrument alone), 40 duets, 24 trios; mono or stereo rendering;
  classical (morceau1/2: cello, flute, oboe, French horn, bassoon) and pop (falldead/mixtape: bass, drums, guitar,
  voice); two themes per piece; the target instrument is in the sequence name.
- Mapping verified: every `wav_files` entry exists; the four repetitions of a sequence are 4/8/16 samples apart in
  length only (rep 4 is shorter); target copies of one mixture are identical files except 20 of 224 groups, which are
  shifted by 128 samples (2.9 ms) against each other (pop mixtures) -> the stored mixture is always the played file.
- The preprocessed HDF5 holds 28-s concatenations (4 repetitions without gaps) of 32 stereo stimuli per subject,
  rebuilt from the solo tracks with gains and panning; it does not match the played wavs and its EEG is ICA-cleaned
  and notch-filtered: not used.

## 4. Stimuli (features)
- The played wav per repetition (raw audio). Solo trials: that wav, role attended. Ensemble trials: the wav with role
  `mixture` (new shared role, `standardise/factors.py`), plus every instrument's track: attended = the target,
  ignored = the others.
- Instrument tracks: the release does not ship the mixing, so `alignment/stems.py` locates each instrument's solo
  recording (same repetition; either theme) in every mixture file by cross-correlation within +-300 samples and fits
  gains by least squares (`alignment/stems.csv`): median residual 1.8 % of the mixture RMS, 1084/1296 tracks at lag 0,
  the others at +-1..5 or +-127..128 samples (2.9 ms; < 1 EEG sample), 2 at -163. 16 tracks come from the other theme
  (e.g. pop_mixtape theme2 mixtures built from theme1 drums). The stored track = the solo wav shifted by its lag
  (name `<solo>_lag<k>` when k != 0), unscaled (gains in stems.csv). Mixtures with residual > 0.1 get no tracks:
  `pop_mixtape_duo_BsDr_theme2_stereo_lcr_{Bs,Dr}_{1,2,3}` (0.43: the bass is not in the shipped channel). The
  `pop_falldead_trio_BsDrVx_theme1_stereo_lcr` bass is nearly absent from the shipped channel (gain ~0, residual 0.08).
- "stereo_lcr" wavs are mono files holding one loudspeaker channel only (fitted gain ratio stereo/mono ~ 2 x the
  panning in the preprocessed yaml); the other loudspeaker's channel is not shipped. Kept as shipped (open question 2).
- Paper: peak-normalised mixtures, loudspeakers (JMlab chorus lcr700, Yamaha DSP-AX2) at +-45 deg, 2.8 m.

## 5. Neural data
- B-Alert X24 (wireless; Bluetooth to an External Sync Unit), 256 Hz, kept. 20 EEG channels F1-F4, Fz, C1-C4, Cz,
  CPz, P1-P4, Pz, POz, O1, O2, Oz, referenced to the left mastoid (not recorded; paper). Units V (MNE info unit 107;
  1-40 Hz SD median 6-13 uV per subject). Template positions (standard_1005).
- Peripherals kept: ECG (ecg), AUX1-3 (misc; the paper lists EOG and EMG among the recorded signals, the AUX
  wiring is not documented), Tilt X/Y/Z (misc, accelerometer). Dropped: ESUTimestamp, SystemTimestamp (16-bit
  counters) and STI 014 (all zero in every subject).
- Bads (45-120 Hz SD in trial windows > 10x the subject's median channel): 0001 O1 (11.2x), 0003 C4 (11.1x, also
  3.1x at 1-40 Hz). Scripts: `tmp/review/scripts/newds/cantisani2019/channels_check.py`.

## 6. Alignment
- Onsets: paper 3.4: a Python script detects the start of playback on the playback PC's sound-card output and sends
  an event through the serial port to the ESU, which timestamps it with the EEG ("within a 10-ms tolerance window");
  `n_ech` is that event as an EEG sample. Trigger type: software (audio-detected, serial; latency and jitter not
  measured by the authors beyond the 10 ms). No stimtrack: no channel tracks the stimulus envelope
  (`tmp/review/cantisani2019/peripherals.png`: AUX/ECG/Tilt spectra, onset-locked means, envelope correlation).
- Duration check: within a sequence, the onset differences in EEG samples match the PC timestamps (median 0 ms, 5-95 %
  +-30 ms: the PC timestamps are jittery); gaps after the previous wav median 1.605 s. Drift EEG vs PC clock
  < ~100 ppm, irrelevant for 6-7 s trials (< 0.7 ms). Drift not corrected; onsets used as shipped.
- `alignment_method` sw_trigger. Proposed grade `medium` if validation confirms the shipped timing.

## 7. Data size
- 2396 trials, 4.3 h of EEG in total (mean 0.54 h, range 0.37-0.56 h per subject; 0007: 212 trials).

## 8. Open questions (recommended defaults)
1. Role `mixture` added to the shared vocabulary for the played ensemble (default: yes; the alternative, no role,
   makes the sink call the mixture "ignored").
2. Stereo trials: only one loudspeaker channel is shipped. Default: store it as shipped and document; the full
   stereo signal could be rebuilt from the solos with the preprocessed yaml's gains/panning, but the shipped channel
   does not match those gains exactly (stems.csv), so a rebuild would be a guess.
3. Instrument tracks: unscaled solo wavs at the fitted lag (default) vs scaled by the fitted gains (gains in
   stems.csv; for stereo files they describe the shipped channel only).
4. Trial = one repetition (6-7 s; default) vs one sequence of 4 (the gaps are known only to the 10-ms software
   precision and would need per-subject stimuli).
