# Preprocessing

`pipeline.py` holds the lazy `Pipeline` of steps on TrialRecords (neural and stimulus streams, `targets` / `on`,
every step recorded in the provenance; see its docstring and `docs/CONVENTIONS.md`), the shared steps (`Resample`,
`Bandpass`, `Reference`, `Compress`, `OnsetEnvelope`) and `preprocess_dataset`, which writes a preprocessed copy of
a dataset in the default format. Stimulus front-ends are in `stimulus/` (`HilbertEnvelope`, `GammatoneEnvelope`,
`Cochleogram`), sensor positions in `neural/sensors.py`, and `training.py` puts them together for model training.

## Training data (`training.py`, 2026-11-28)

For large stimulus-response models (match-mismatch decoders on many EEG/MEG datasets): a standardised dataset
becomes a new default-format dataset with the neural data at one rate, a gammatone cochleogram per stimulus and the
sensor positions with every neural file.

    python -m cnsp_datasets.preprocess.training <standardised_dir> <out_dir> --sfreq 512 --cochleogram-fs 100 \
        --bands 64 [--audio-fs 16000] [--subjects 001 002] [--max-trials 2] [--n-jobs 3] [--cochleogram-workers 4]

```python
from cnsp_datasets.preprocess.training import TrainingConfig, prepare_training_dataset
from cnsp_datasets.reader import read_dataset, load_neural, load_feature
prepare_training_dataset(std_dir, out_dir, TrainingConfig(sfreq=512, cochleogram_fs=100, n_bands=64), n_jobs=3)
df = read_dataset(out_dir)
raw = load_neural(df.loc[0, ("trial", "neural_path")])          # 512 Hz, positions, bads, annotations
coch = load_feature(df.loc[0, ("attended", "cochleogram")])     # {"fs": 100, "data": (64, n_frames), ...}
```

- **Output.** `read_dataset(out_dir)` works as for any standardised dataset. Each stimulus slot (`attended`,
  `ignored`, ...; one per stream of competing-talker trials) has a `cochleogram` column (npz in
  `derivatives/cnsp_features/<modality>/cochleogram/`, written once per stimulus). The audio is dropped unless
  `--audio-fs` keeps it, resampled (e.g. 16 kHz for waveform encoders such as wav2vec 2.0 / HuBERT / Whisper);
  TextGrids and transcripts are copied; other array features (shipped envelopes) are resampled to the cochleogram
  rate. `dataset_description.json` has the full configuration (`CnspTraining`), the pipeline
  (`CnspPreprocessing`), the source (`SourceDatasets`) and the source's metadata; `training_report.json` the
  hours, sizes and position sources; `sensor_positions.tsv` one row per trial.
- **Resumable and parallel.** Trials already written are skipped before anything is computed; a resume with
  another configuration is refused. `--n-jobs` worker processes compute the neural data (at most 2 x n_jobs trials
  in flight, so memory stays bounded) and each stimulus feature once, in the worker of the first trial that uses
  it (`--cochleogram-workers` threads each); the main process only writes. Neural files are read lazily, 32
  channels at a time.

### Neural resampling (`pipeline.Resample`, `resample_array`)
- Polyphase resampling (`scipy.signal.resample_poly`) with exact rational factors from the decimal rates, so
  fractional rates are exact (1017.25 -> 512 Hz: 2048/4069; 24414.0625 -> 512 Hz: 1/5 then 8192/78125).
- Anti-alias filter: Kaiser-window linear-phase FIR, delay compensated (zero phase), designed per stage
  (`resample_plan`): flat (ripple < 0.001 dB) up to 0.4 x the new rate (204.8 Hz at 512 Hz), >= 80 dB down from
  the new Nyquist (256 Hz) on. Measured: sinusoids above the new Nyquist come out at <= -89 dB. Both are options
  (`pass_ratio`, `atten_db`). scipy's own default (Kaiser beta 5, cutoff at the new Nyquist) is only -6 dB at
  Nyquist and aliases the band just above it; `anti_alias="scipy"` keeps it to reproduce old results.
  `info["lowpass"]` becomes the pass-band edge (MNE's convention).
- Downsampling by 4 or more starts with an integer decimation whose stop band begins at fs1 - fs_out / 2 (only
  what would fold into the final band), chosen to make the next stage's up factor smallest (48 kHz -> 100 Hz:
  /240 then /2).
- Timing: output sample k is at k / fs_out (t = 0 kept); the output has ceil(n x fs_out / fs) samples. Edges are
  padded along the line through the first and last samples, so DC offsets (BioSemi) do not ring.
- Never upsampled: a recording below the target keeps its native rate (`below="keep"`, recorded in the provenance
  `resampling`), or is left out (`--below-target skip`) or raises (`error`). `cochleogram_fs="neural"` needs a
  single output rate.
- Bads stay in the data and in `info["bads"]`; annotations, channel types, positions, `dev_head_t`, digitisation
  and the provenance are kept; the filter (stages, taps, pass/stop edges) is recorded in the provenance
  (`resampling`) and the step in `preprocessing`.

### Cochleogram (`stimulus/cochleogram.py`)
Per band: causal gammatone (order 4, 1.019 ERB, exact IIR of `envelope.gammatone_sos`, 0 dB at its CF) ->
half-wave rectification -> power 0.3 (before smoothing, as `GammatoneEnvelope` and Biesmans et al. 2017; `"log"`
takes log10 after smoothing, floor 1e-6; `None` linear) -> the same zero-phase anti-alias resampler as the neural
data, to `fs`. Bands are equally spaced on the ERB-rate scale (Glasberg & Moore), default 64 from 80 Hz to 8 kHz;
a band whose CF is above 0.45 x the audio rate (16 kHz audio: CF > 7.2 kHz) is set to 0 and `band_valid` False,
so every dataset has the same bands. Multichannel audio is averaged (identical channels: the first one).
- **Frame timing.** Frame k is the band envelope at t_k = k / fs after the first audio sample. The stimulus starts
  at t = 0 of its trial (events.tsv onset 0), so frame k lines up with neural sample k x sfreq / fs. The
  filterbank is causal (nothing before a sound; test), so the only delay is the gammatone's own (half level of a
  1 kHz tone burst 4.3 ms after its onset, at 100 and 512 frames/s); the smoothing adds no delay and spreads an
  abrupt onset over about +-1/fs (leakage 40 ms before an onset < 1 % of the plateau at 100 frames/s).
  n_frames = ceil(n_audio x fs / fs_audio). The npz has `fs`, `data` (bands, frames, float32), `center_freqs`,
  `bandwidths`, `band_valid`, `t0` (0.0), `compression`.
- **Rate.** Default 100 frames/s, the frame rate of common speech front-ends (10 ms hop log-mel, wav2vec 2.0 /
  HuBERT features at 50 Hz, Whisper at 100 Hz) and enough for cortical envelope tracking (< 40 Hz). `"neural"`
  gives the neural rate (512 Hz: band envelopes up to 205 Hz, F0 periodicity for brainstem-type responses), five
  times larger.
- Levels are as the wav files have them (no per-stimulus normalisation); normalise at the point of use.
- Speed: ~7 s per minute of 48 kHz audio on one thread for 64 bands (~2.3 s on four).

### Sensor positions (`neural/sensors.py`, `SensorPositions`)
- EEG positions are classified: compared with every MNE built-in montage on the same channel names (within 0.5
  mm: `template` + montage name), otherwise `digitised` (or a non-standard template: see the dataset's notes).
  Scalp EEG without positions gets the matching template (`standard_1005` for 10-05 names, or a cap montage whose
  channel set is exactly the recording's: letter-number names such as A1..D32 are ambiguous, so no subsets),
  recorded as `template`, never as digitised. Ear-EEG montages (ear, around-ear / cEEGrid, in-ear) and iEEG get
  none and are flagged: decided per dataset with the user (`docs/DEFERRED.md`, "Montages").
- Written as for any EEG dataset: `electrodes.tsv` + `coordsystem.json` per session (now with
  `CnspPositionSource` and `CnspTemplateMontage`) and the `.vhdr` `[Coordinates]`.
- MEG: the fif keeps sensor positions and orientations, `dev_head_t`, fiducials, HPI coils and head shape
  (checked after resampling). The sink also writes `sub-<s>_ses-<s>_sensors.tsv` (every MEG and reference sensor:
  position and coil normal in the device frame, coil type, status) and `_coordsystem.json` (BIDS MEG fields,
  fiducials and HPI coils in head coordinates, head-shape count, the session's first `dev_head_t`), and each run's
  `dev_head_t` as `CnspDevHeadT` in its `_meg.json`.
- The provenance field `sensor_positions` (`eeg`: source, montage, counts; `meg`: coil types, whether
  `dev_head_t` was measured, fiducial / HPI / head-shape counts) is summarised per trial in
  `sensor_positions.tsv`.

### Delay compensation (`Cochleogram(compensate_delay=...)`, 2026-11-30)
Default `None` (causal, as above). `"group"` advances each band by the group delay at its CF, measured on the actual
SOS filter at the audio rate (-dphase/domega + the integer delay; rounded to audio samples), before rectification;
`"peak"` by the peak of the impulse response's Hilbert envelope. Measured (any audio rate 16-48 kHz): group delay
18.72 ms at 80 Hz, 8.14 ms at 482 Hz, 3.54 ms at 1.41 kHz, 1.54 ms at 3.54 kHz, 0.70 ms at 8 kHz (= 4 / (2 pi b),
b = 1.019 ERB, within 0.1 %; the formula 3 / (2 pi b) is the envelope peak, 14.1 ms at 80 Hz). After "group" the
envelope of a 4 Hz AM tone at CF lags the modulation by < 0.12 ms in every band (test); "peak" leaves 25 % of the
group delay. The delays used are returned as `delays_s`.

## Numpy export (`cnsp_datasets/export/npy.py`, 2026-11-30)
Plain float16 arrays for deep-learning pipelines that do not read MNE (DL pilot on 24 datasets):

    python -m cnsp_datasets.export.npy <standardised_dir> <out_dir> [--sfreq 128] [--stim-fs 512] [--n-jobs 2]

- `neural/sub-<s>_ses-<ses>_run-<r>_<ns_type>.npy`: (channels, samples) at 128 Hz (`Resample`, never upsampled),
  one montage per file, bads kept; sidecar `.json` with channels, bads, annotations, resampling, positions source.
- `stimuli/<stim>_gammatone.npy`: (64, frames) at 512 Hz, `Cochleogram(compression=None, compensate_delay="group")`
  (linear: apply the power law downstream, on max(x, 0): at 512 frames/s the low bands keep rectified fine
  structure and dip below 0), one file per unique stimulus.
- `trials.tsv` (one row per trial: files, rates, condition and factors, per slot the stimulus id / file / onset /
  duration, bads, the source provenance as `prov_*`), `channels_<ns_type>.json` (channel sets: names, types, units,
  positions, position source; per file its set and bads), `stimuli.json` (centre frequencies, bandwidths, group /
  envelope-peak / formula delays, per stimulus its scale and error), `dataset.json` (repository commit,
  configuration, source and its commit, alignment grade, corrections).
- **float16.** Neural: per trial and channel, minus its least-squares line, divided by its robust SD (1.4826 MAD,
  raised so that no sample exceeds 30000), with `offset`, `slope`, `scale` (float32) in the sidecar:
  x = stored * scale + offset + slope * t (`decode_f16`). Raw volts would underflow (6e-8) and a 30 mV BioSemi offset
  would leave ~15 uV resolution; normalised, the error is ~2e-4 of each channel's RMS. Gammatone: divided by its
  max |x| per stimulus (`scale` in stimuli.json); relative band levels kept.
- Resumable (a file whose sidecar exists is skipped; the tables are rebuilt from the sidecars); `--n-jobs` worker
  processes. The queue that standardises, exports and moves the exports to woody: `data_campaign/scripts/run/dl_export.py`.

### Template forward models (`neural/forward.py`, 2026-11-30)
Per dataset and montage, a leadfield from the 200 Schaefer-2018 parcels (7 networks) to the sensors, on fsaverage
(no individual MRIs), for models that work in a common source space:

    python -m cnsp_datasets.preprocess.neural.forward <std_dir | infos_dir> [...] <out_dir> [--templates DIR]
    python -m cnsp_datasets.preprocess.neural.forward_figures <out_dir> <figure_dir> [--topo NPZ ...]

- Source space fsaverage ico-5, dipoles fixed normal to the cortex (5 mm from the inner skull). Parcel leadfield =
  sign-flipped mean of its dipoles' leadfields (`mne.label_sign_flip`), i.e. 1 A*m spread over the parcel;
  `flip_energy_frac` (energy of the flip-mean pattern / energy of the parcel's first singular component) is its
  quality number. Parcel names, network, hemisphere, centroid (fsaverage MRI ~ MNI305 mm) and dipole counts are
  stored with it.
- EEG: 3-layer fsaverage BEM (0.3/0.006/0.3 S/m); positions as stored (digitised or template, recorded), brought
  to fsaverage by a similarity fit of anchors (fiducials; for spherical templates the 10-20 equator and vertex)
  and a similarity ICP onto the scalp; spherical templates whose names are all 10-05 names use MNE's
  standard_1005 positions. Non-EEG channels dropped, data order kept, bads listed and included; unreferenced
  (`leadfield`) and average-referenced over all EEG channels (`leadfield_avgref`; `average_reference(...,
  exclude=bads)` without the bads). Channels without positions and ear-EEG montages (acq ear / aroundEar /
  inEar) are left out and listed.
- MEG: 1-layer inner-skull BEM; sensors, compensation grade and dev_head_t as stored, the recording's head frame
  taken as fsaverage's, with fsaverage scaled uniformly to the recording's fiducials (user, 2026-12-01;
  `scale_template`, equal to `mne.coreg.scale_mri` to 1e-6 on yang2026_ru sub-001, scale 0.891; unscaled
  differed by 49 %). One model per subject, session and sensor set, at the head position of the run nearest the
  session's mean (spread recorded in the summary). KIT reference sensors are ignored (no compensation); sensors
  inside the inner skull that are bad or have corrupt positions are dropped (match models to data by `ch_names`).
- Input: a standardised dataset (headers and sidecars only; fif headers are read up to the first data buffer) or
  saved infos (the export driver's `<hash>-info.fif` + `files.tsv`), so models can be recomputed after the data
  are deleted. Output: `<out_dir>/<dataset>/forward_<montage>.npz` + `forward_summary.json` (which file uses which
  montage, skipped files, coregistration numbers), `<out_dir>/index.json`. Resumable: montages are cached by a
  content hash.
