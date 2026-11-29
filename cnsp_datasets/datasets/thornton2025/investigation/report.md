# thornton2025: onsets from the authors' microphone cross-correlation, not re-verifiable (2026-11-24/28, written up 2026-11-29)

**Sign convention.** Decoder lag sweep: stimulus shifted by s against the EEG, s > 0 = stimulus later; a peak at
s > 0 would mean the response comes later than the shipped onset implies (the onset is early). Template offsets as in
`docs/VALIDATION.md` (d > 0 = the thornton2025 response comes later than the reference's).

**Summary.** The release ships EEG and audio already cut to start together: the authors cross-correlated the
headphone sound recorded by microphones in the ear modules with the original audio (paper II.B). The microphone
signals are **not** shipped, so the onsets cannot be re-measured, drift cannot be estimated (no markers, EEG cut to
the audio length), and the DNN offset cannot be computed (two in-ear channels, no 10-20 montage). The adaptor keeps
the shipped timing (`stimtrack_xcorr`, by the authors); the report exists because the timing rests on evidence that
is not in the release. What the EEG can say: the forward TRF of the attended stream peaks at **172 ms** with nothing
before 0 ms (run 2: low tier pass, r 0.021, 10/19 participants), the backward decoders put attended above ignored in
**17/19** (envelope) and **16/19** (onset envelope) participants, and the decoder lag sweep peaks at **0 ms** (CI
[0, 0] at 31-ms steps) in every participant, i.e. trials and participants share one offset. The absolute offset
against a reference is not measurable here (template match CI -97..+86 ms). Grade medium.

## 1. Question
1. The shipped onsets come from an offline microphone cross-correlation whose inputs are not released: is the shipped
   timing consistent with the EEG, and can its absolute offset be checked?
2. Is there drift between the Bluetooth EEG clock and the audio?

## 2. Data
- Zenodo 10260082 (`icl_earEEG_dataset.zip`): 19 participants in the h5 (18 in the paper), 16 trials of 135-240 s,
  two dry in-ear channels (`left_ear`, `right_ear`, both re FT7) at 256 Hz, z-scored per trial upstream; attended and
  ignored wavs (44.1 kHz), diotic. sub-002 trial 1 is empty: 303 trials.
- Run-2 copy `tmp/review/thornton2025/run2/standardised` (303 trials, 14.9 h, template positions since 2026-11-28)
  and its validations `run2/validation` and `run2/validation_templatepos` (identical low-tier numbers).
- Attention check on the November flat copy (`tmp/review/thornton2025/figures/aad_{env,onset}.json`).
- No reference dataset can be matched channel by channel (no other two-channel in-ear montage at FT7).

## 3. Method
Script in `data_campaign/scripts/investigation/`: `thornton2025_aad_check.py` (moved from
`tmp/review/scripts/earEEG/aad_check.py`; paths via `paths.py`, `FlatSourceV1` -> `cnsp_datasets.reader.open_source`).
1. Validation, low tier (forward model, 0.5-8 Hz, 64 Hz, attended audio, original FT7 reference):
   `python -I -m cnsp_datasets.validate <run2 standardised> <out>` (run2-validation worktree, retiered at `3cf81a8`).
2. Backward decoders per participant (leave-one-trial-out ridge, both channels, 0.5-8 Hz, 64 Hz, EEG lags 0-500 ms),
   held-out r with the attended and the ignored stream, 30-s accuracy, and the held-out stimulus shifted by -1..+1 s
   in 31-ms steps (subject-bootstrap CI of the grand peak):
   ```
   python -I data_campaign/scripts/investigation/thornton2025_aad_check.py <standardised> <out> --feature env
   python -I data_campaign/scripts/investigation/thornton2025_aad_check.py <standardised> <out> --feature onset
   ```
3. Template offset (0.5-8 Hz, accou2023 and schueller2024 grand TRFs) and drift: from the run-2 validation.

## 4. Results
### 4.1 Forward TRF and validation (run 2)
- Low tier: mean r **0.021** (median 0.022), p_circ 0.020, p_mismatch 0.048, **10/19** participants individually
  significant; pass. Coherence 0.5-8 Hz: 0.037 vs null 0.026, p 0.0099, 15/19; pass. MLR (30-60 Hz) fails (256 Hz,
  two dry ear channels); brainstem not run.
- TRF peak **172 ms** (summary); the GFP has two lobes at ~100 and ~190 ms and no structure before 0 ms beyond the
  pre-stimulus level.
- Offsets against accou2023: pooled -25 ms, **CI -97..+86 ms**, 6 of 19 participants not estimable; schueller2024:
  median -5 ms, CI -99..+84 ms. Uninformative (two channels, low SNR); the per-trial jitter (SD 245 ms, 26 offsets at
  the search edge) and the drift estimate (+204 +- 330 ppm) are noise at this SNR.

![Run-2 validation](validation_run2.png)
*Run-2 validation: per-participant r against the circular-shift null (top left), the 0.5-8 Hz TRF of the two
channels and its GFP (top right), the 30-60 / 30-250 Hz GFP (bottom left) and envelope coherence (bottom right): look
at the TRF lobes at ~100 and ~190 ms with nothing earlier than 0 ms, and the flat high-frequency curves (no MLR at
256 Hz).*

### 4.2 Attention and lag sweep (backward decoders)
- Envelope: attended r 0.025 vs ignored 0.009, attended > ignored in **17/19** (Wilcoxon p 7e-5), 30-s accuracy 0.58.
- Onset envelope: 0.027 vs 0.012, **16/19** (p 2e-4), 30-s accuracy 0.65.
- Lag sweep: grand peak **0 ms**, bootstrap CI [0, 0] at 31-ms resolution, for both features; every participant's
  curve peaks at 0. The decoders are trained on the shipped alignment, so this shows one common offset across trials
  and participants (no trial or participant misaligned by more than ~30 ms), not the absolute offset.

![Attention, onset envelope](aad_onset.png)
*Left: held-out r with the attended vs the ignored stream per participant (onset envelope); right: r against the
held-out stimulus shift, per participant (thin) and mean (black): look at 16/19 points above the diagonal and every
curve peaking at 0 ms.*

![Attention, envelope](aad_env.png)
*The same for the Hilbert envelope: 17/19 above the diagonal and a broader peak, again at 0 ms.*

## 5. Alternatives considered
- **Re-measuring the onsets**: impossible (microphone recordings not released).
- **Brain-based onsets** (template match or DNN): not possible or not informative (no 10-20 montage for the DNN;
  template-match CI +-90 ms).
- **Drift correction**: no markers; the validator's estimate is noise (+-330 ppm); not applied.

## 6. Decision
- Default: shipped timing (EEG and audio start together, as cut by the authors), `alignment_method`
  `stimtrack_xcorr`, trigger type hardware (microphone), no drift; no option changes it.
- Proposed by the explorer 2026-11-24 (notes §10, "Open questions": medium vs good); grade **medium** recorded in the
  hand-over of 2026-11-28 (overnight datasets).

## 7. Caveats
- The onset method is the authors' and cannot be checked; the EEG checks are relative (decoder sweep) or confirmatory
  (TRF latency). An offset of a few tens of ms common to all trials would not be detected; nor would a drift below
  ~100 ppm (Bluetooth EEG clock; ~24 ms over a 240-s trial at 100 ppm).
- Whether the authors corrected drift between the EEG and audio clocks is not stated.
- The attention check ran on the November flat copy (pre-restructure); its low-tier numbers equal the run-2 ones
  (mean r 0.02107 both), so the data are the same, but the decoder check itself was not rerun on run 2.
- The per-trial decoder lag (e.g. per story) was not saved; the sweep is per participant over all trials.
