# broderick2019_natural notes

## Shared readers (broderick2019_natural/cnd.py)
The three Broderick 2019 adaptors (natural, av, cocktail) read the same Dryad package and use `cnd.py`:
`read_eeg` (128 BioSemi channels A1..D32 + M1/M2 as misc when the file has `mastoids`, µV -> V, 128 Hz) and
`words_textgrid` (word tier from `Run<k>.mat`). Orientation: the files store (n_times, n_channels). The old adaptors
used two heuristics (natural/av concatenated the mastoids before deciding whether to transpose, which fails for a
channels-first file; cocktail transposed first). Both gave the same result on the shipped (n_times, 128) files;
`cnd.channels_first` now decides by the channel count (128 or 2) and raises on any other shape. `utils.py` is the
old TextGrid writer, kept only for other adaptors until they migrate.

## Restructure 2026-11-25 (not yet re-validated on data)
- BaseAdaptor; `mode` checked with `choice`.
- EEG through `cnd.read_eeg` (same values; orientation by channel count, see above).
- Word TextGrids through `iohelpers.textgrid`: long format (the header no longer says "short"), xmin 0, gaps
  between words filled with empty intervals, quotes escaped; overlapping words now raise. Reverse mode: words
  mirrored about the envelope duration, as before.

## Audio from OpenNeuro ds004408 (`audio_dir`, 2026-11-27; off by default, unverified on the Dryad files)
The natural-speech wavs are not on Dryad but are in the OpenNeuro re-release ds004408 (`stimuli/audio01..20.wav`,
44.1 kHz stereo; adaptor `broderick2019_natural_openneuro`). Download key `broderick2019_natural_audio` fetches only
those wavs (640 MB). With `audio_dir=<ds004408 download>` every trial also gets feature `audio`: audio{trial}.wav
for natural trials and the same wav time-reversed for reverse trials (the reverse-speech stimuli are the natural
segments played backwards; the adaptor already used the reversed natural envelope for them).
- **Mapping trial k <-> audioNN:** the Dryad envelope `audio{k}_128Hz.mat` lengths (from the 2026-11-18 validation,
  `stim_s`) equal the duration of `audio{k:02d}.wav` + 0.2-2.0 samples at 128 Hz for all 20 trials, and each is
  nearest to its own wav. Not checked on the envelope contents: the Dryad files are not on disk and need a token.
- **Check on load:** each wav's Hilbert envelope at 128 Hz must match the shipped (natural) envelope, r >= 0.5 with
  the peak within 1 sample of lag 0 (`envelope_match`), else ValueError. Tested on synthetic data only; the first
  run with the Dryad files is the real verification (look for the log lines "vs the shipped envelope").
- **Reversed timing:** the shipped envelopes are 0.2-2.0 samples longer than the wavs, so the reversed envelope (and
  the reversed word TextGrid, mirrored about the envelope duration) sits up to 2 samples (16 ms) later than the
  reversed wav. The reversed wav defines the played timing exactly (if the played file was the wav reversed); the
  envelope default is unchanged. To decide with the Dryad files: re-derive the reverse envelope from the reversed
  wav, or mirror the words about the wav duration.
- Subject numbers: ds004408 sub-XXX are not Dryad SubjectN (see broderick2019_natural_openneuro/notes.md).

### Verified on the Dryad files (2026-11-27)
Dryad package downloaded to `tmp/review/broderick2019_natural/dryad/` (all parts, ~14 GB); check script
`tmp/review/scripts/broderick_dryad_audio_check.py`, results `tmp/review/broderick2019_natural/dryad_audio_check/`.
- **Natural: exact.** For all 20 trials the Hilbert envelope of `audio{k:02d}.wav` (mean of channels, resampled to
  128 Hz) reproduces the shipped `audio{k}_128Hz.mat`: r >= 0.999999, peak at lag 0 (sub-sample lag < 1e-4
  samples), identical lengths. Trial k <-> audioNN mapping confirmed on the envelope contents.
- **Reverse:** the Dryad "Natural Speech - Reverse" part ships EEG only; its Readme: "Stimuli correspond directly to
  the stimuli found in the Natural Speech Experiment played in reverse"; EEG "time locked to the onset of the speech
  stimulus". So the played stimulus is the reversed wav and the adaptor's reversed natural envelope is its only
  envelope. The 128 Hz envelope is 1.3-7.7 ms longer than the wav (ceil to whole samples), so mirroring the envelope
  (and the word TextGrid) about the envelope's length places them 1.3-7.7 ms (< 1 sample at 128 Hz) later than the
  reversed wav. Mirroring about the wav's duration removes this.
- **Applied (user, 2026-11-27):** the audio is on by default (`audio_dir="ds004408"`; `None` leaves it out), and
  reverse trials mirror the envelope (resampled onto the mirrored time base) and the words about the wav's
  duration. Check on all 20 trials: natural envelope vs wav r 0.999999 at 0 ms; reversed envelope vs reversed wav
  r >= 0.997 at -0.11..+0.17 ms (was 1.3-7.7 ms late). Without audio the old mirroring (about the envelope) is kept.
