# pkueeg2025: inferred mp3 onset shift, marker drift 76.8 ppm kept against a 47-ppm DNN estimate, two decoder-measured session offsets (2026-11-22, written up 2026-11-29)

**Sign convention.**
- DNN offsets (accou2023 match-mismatch classifier `fs128_1020-64_broadband`): negative = the pkueeg2025 response comes later than accou2023's. This is the opposite sign to the TRF match offset d of `docs/VALIDATION.md`, where d > 0 = later.
- Drift: positive = the EEG clock runs fast (the marker interval is longer than the audio); the adaptor stretches the trial window by (1 + drift).
- Session offsets: the EEG of the story starts this many seconds before its start marker (negative = earlier).

**Summary.** Each story has one start and one end marker. The markers are not sample-locked (~2 ms jitter), and there is no stimtrack. The adaptor departs from the shipped timing in three ways:
1. Onset = start marker + **23.02 ms**. The player kept the mp3 encoder padding: marker interval minus the full-frame mp3 length is constant (~62 / 32 ms), whereas minus the gapless length it is not. The shift is inferred, not measured.
2. A drift correction of **76.8 ppm** on the NeuroScan days (days 1-2), from marker intervals vs mp3 length. Day 3 (Neuracle, 27 ppm, CI includes 0) is not corrected.
3. Constant offsets of **-12.660 s** (sub-01 day 3) and **-10.443 s** (sub-11 day 3), measured by a decoder trained on other subjects. sub-25 day 3 is flagged suspect.

Brain-based checks:
- The DNN estimator, which is unbiased on weissbart2019, puts the NeuroScan drift at **47 ppm [37, 57]**; a backward decoder puts it at 22-24 ppm. Decoder r and 30-60 Hz TRF SNR cannot separate 47 from 76.8 ppm. The user kept 76.8 ppm (2026-11-22).
- After the +23 ms shift, the DNN puts the response **74-79 ms (NeuroScan) and 42 ms (Neuracle)** later than accou2023's. This is documented, not applied.

Grade **poor**.

## 1. Question
1. Where does the sound start relative to the start marker, given that the markers are software-like and the audio is mp3?
2. Is there clock drift between EEG and playback, and how large is it (two EEG systems)?
3. Why do some day-3 sessions not track the envelope at the marker alignment?
4. Is the absolute latency plausible?

## 2. Data
- OpenNeuro ds008834 v1.0.4 (PKUEEG): 25 participants x 50 stories (193-326 s, mp3) over three days. Days 1-2 were recorded with NeuroScan SynAmps2, day 3 with Neuracle NeuSen W.
- Download and pilot copy (sub-01..12, 600 trials) in `tmp/review/pkueeg2025/`. The pilot standardised copy no longer exists; on 2026-11-29 `run2/` held only the download, still in progress.
- Evidence:
  - explorer tables and figures in `tmp/review/pkueeg2025/scratch/`;
  - drift re-estimation in `tmp/review/pkueeg2025/drift_reestimate/` (caches, `results/`);
  - validation in `tmp/review/pkueeg2025/validation/`.
- References:
  - accou2023 (the classifier);
  - weissbart2019 (stimtrack, drift 1.2 ppm), for the estimator bias check;
  - herrmann2025 (TRF peak latency).

## 3. Method
The scripts are in `data_campaign/scripts/investigation/`:
- moved from `tmp/review/pkueeg2025/{scripts,drift_reestimate/scripts}/` and `tmp/review/scripts/pkueeg2025_validate.py`;
- renamed `pkueeg2025_*.py` / `pkueeg2025_drift_*.py`, with paths via `paths.R`;
- they read the deleted pilot copy and caches.

1. mp3 lengths (gapless and full-frame), marker table, and drift fit per system: `pkueeg2025_audio_info.py`, `pkueeg2025_markers.py`, `pkueeg2025_drift_fit.py`. The fit is interval - full length = c + drift x length, with subject intercepts and a story bootstrap.
2. DNN offset and early/late drift check on the pilot output (+23 ms and 76.8 ppm applied): `data_campaign/scripts/dnn_drift_check.py`.
3. Session offsets:
   - envelope-EEG cross-correlation (1-8 Hz, GFP, ±60 s): `pkueeg2025_session_xcorr.py`;
   - a backward decoder trained on day 3 of the other pilot subjects (59 ch, lags 0-406 ms, 64 Hz), scanned over ±60 s (±30 min for sub-11): `pkueeg2025_decoder_scan.py`;
   - LOTO check after the correction: `pkueeg2025_verify_backward.py`;
   - signal check of sub-25 day 3: `pkueeg2025_session_quality.py`;
   - figure: `python -I data_campaign/scripts/investigation/pkueeg2025_session_offset_plot.py <out.png>`.
4. Drift re-estimation on uncorrected trials (applied drift 0):
   - B = DNN lag in 30-s blocks vs time in story; C = LOSO backward decoder shift scan in 30 / 60-s windows. Theil-Sen slopes, pooled per system with subject-bootstrap CIs.
   - Estimation: `pkueeg2025_drift_run.py <sub> <day> <drift>` (driven by `batch.sh`), `pkueeg2025_drift_estimate.py`, `pkueeg2025_drift_analyse.py`.
   - Bias check on weissbart2019: `pkueeg2025_drift_refcheck.py <sub> <inj>`, `pkueeg2025_drift_refanalyse.py`.
   - Candidate corrections (0 / 24 / 47 / 76.8 ppm) scored by held-out decoder r and 30-60 Hz TRF SNR: `pkueeg2025_drift_validate_candidates.py`.
5. Pilot validation: `pkueeg2025_validate.py` (validator on 57 common channels, average reference).

## 4. Results
### 4.1 Onset: mp3 padding
- Marker interval minus the gapless length is 54-115 ms and varies by story (SD 8-10 ms within a session).
- Marker interval minus the full-frame length (frames x 1152) is a near-constant **~62 ms (days 1-2) / ~32 ms (day 3)**, residual SD ~3 ms.
- So the player played whole mp3 frames, and the encoder/decoder delay most likely preceded the first gapless sample: 1105 samples = 23.02 ms, or 12.0 ms if the decoder strips 529 samples.

### 4.2 Drift
- Markers (A), pooled within subject:
  - day 1 70.1 ppm, day 2 98.5, days 1+2 **76.8 ppm** (story bootstrap 68.7-107.3);
  - day 3 **27.1** (-4.6-62.4);
  - residual SD ~3 ms; per-subject Theil-Sen estimates ±100 ppm.

  The 300-s rests exceed 300 s by 34.6 ms (NeuroScan) vs 5.8 ms (Neuracle). That this depends on the EEG system points to the EEG clocks.
- DNN on the pilot with 76.8 ppm applied:
  - days 1 / 2: late minus early +6.4 / +9.4 ms, i.e. a residual of -27 / -40 ppm (an overshoot);
  - day 3 (uncorrected): -3.8 ms, +18 ppm.
- Re-estimation on uncorrected trials (12 pilot subjects; 10 on day 3):

  | system | A markers | B DNN | C30 decoder | C60 decoder |
  |---|---|---|---|---|
  | NeuroScan days 1+2 | 76.8 [68.7, 107.3] | **47.4 [36.6, 56.5]** | 23.9 [15.9, 29.3] | 21.8 [13.5, 27.7] |
  | Neuracle day 3 | 27.1 [-4.6, 62.4] | **28.3 [13.2, 39.2]** | -5.7 [-13.5, 7.4] | 5.1 [-6.0, 14.3] |

  - NeuroScan B: 10 of 12 subjects lie at 44-66 ppm.
  - Bias check on weissbart2019 (truth ~1 ppm): B +1.3 [-21.9, 20.1], C30 +20.3, C60 +33.4. B recovers an injected 50 ppm as -50.1.
- Candidate corrections, NeuroScan (0 / 24 / 47 / 76.8 ppm):
  - decoder r 0.2345 / 0.2347 / 0.2347 / 0.2344; every non-zero candidate beats 0 (p 0.0005-0.016), but 76.8 vs 47 gives p 0.79;
  - 30-60 Hz TRF SNR in the offset window, median 1.09 / 1.15 / 1.20 / 1.31 (76.8 vs 47: p 0.18).
- Candidate correction, Neuracle (27.1 vs 0 ppm): decoder r p 0.13; TRF SNR 1.15 -> 1.38 (p 0.084).

![Marker interval minus mp3 length](err_vs_length.png)
*Marker interval minus full-frame mp3 length against the length, per day (colours: subjects). Look at the near-constant ~62 / 62 / 32 ms offset with a small slope. The slope is the marker drift, measured on a short lever arm (193-326 s).*

![Drift per subject](drift_per_subject_estimates.png)
*Per-subject drift with story-bootstrap CIs for the DNN (B, blue) and the decoder (C30 / C60), pooled values dashed, marker estimate A in black; NeuroScan left, Neuracle right. Look at B clustering near 47 ppm, below A's 76.8, and C lower still on NeuroScan.*

![Candidate corrections](validation_candidates.png)
*Residual drift (B, C30), held-out decoder r and 30-60 Hz TRF SNR per subject for each applied drift; NeuroScan top, Neuracle bottom. Look at the flat decoder r between 24 and 76.8 ppm and the noisy SNR: the data do not choose between 47 and 76.8.*

### 4.3 Session offsets
- sub-11 day 3:
  - pooled decoder peak **-10.443 s** (r 0.194 vs noise SD 0.010; r at 0: -0.003);
  - all 17 trials peak at -10.42..-10.47 s;
  - searching for all 50 stories anywhere in the session finds only the 17 day-3 stories, all at marker - 10.44 s.
- sub-01 day 3:
  - pooled peak **-12.660 s** (r 0.071 vs 0.006);
  - per-trial maxima over ±60 s: 9/17 trials at -12.64..-12.69 s; the other 8 at scattered lags (r 0.06-0.09, near the per-trial noise level).
- After the correction (LOTO backward model), the best lag is the same as in the control:
  - sub-11 day 3: mean r 0.240 (trials 0.153-0.282; was -0.001);
  - sub-01 day 3: 0.128 (0.042-0.166; its day 1 gives 0.121);
  - control sub-09 day 3: 0.225.
- Subjects 13-25, all days: every session peaks within -21..+34 ms of the marker alignment, except sub-25 day 3. That session shows no tracking at any lag within ±30 min, and from ~400 s all channels, including ECG/EOG, carry the same signal.

![Session offsets](session_offset.png)
*Subject-independent decoder r against EEG lag relative to the marker (top) and each trial's best lag (bottom), day 3 of sub-11, sub-01 and a control. Look at the single sharp peak at -10.44 / -12.66 s instead of 0, and the 9 of 17 sub-01 trials that reach it individually.*

### 4.4 Latency
- DNN (pilot, after +23 ms and 76.8 ppm): day 1 **-74.1 ms** [-79.5, -64.4], day 2 **-79.0** [-83.1, -75.4], day 3 **-41.8** [-44.6, -39.6]. The two setups differ by ~35 ms.
- Validation (pilot):
  - the low tier passes on all days (backward median r 0.238 / 0.218 / 0.237, 12/12 subjects; forward 0.059 / 0.061 / 0.056);
  - TRF peaks at 207 / 213 / 178 ms vs 152 ms for herrmann2025;
  - MLR passes only on day 2 (2/12 subjects; not treated as established); brainstem fails.

![DNN offsets per subject](dnn_offsets_per_subject.png)
*DNN offset per subject and day for the first and last 60 s and for all windows. Look at the tight -74 / -79 ms clusters on the NeuroScan days and -42 ms on day 3, and the small late-early shift (+6 / +9 ms) that indicates the drift overshoot.*

## 5. Alternatives considered
- **No onset shift (0 ms) or 12 ms**: the authors segment at the marker. The 23.02 ms follows from full-frame playback with an encoder delay of 1105 samples. None of the three can be tested without a stimtrack.
- **Drift 47 ppm (B) on NeuroScan, 27 ppm on Neuracle**: recommended by the re-estimation (moderate / low-moderate confidence). The user rejected it for now (2026-11-22); it is logged for the second pass. Using 76.8 instead of 47 gives an error of ~9 ms at the end of a 300-s story.
- **`align.scan.joint_fit` + `pooled_drift`**: not used. It collapses to ~0 ppm with an implausibly small SE (integer-lag bias).
- **Per-story or per-subject drift**: too noisy (±100 to ±300 ppm).
- **Onset correction by the DNN offset (+75 / +42 ms)**: not applied (user, 2026-11-22: document only).
- **Dropping sub-01 / sub-11 day 3**: rejected. The offset is constant and was verified after the correction.

## 6. Decision
- Onset = start marker (`events.tsv` sample) + `onset_shift_s` + `SESSION_OFFSET_S` for (1, 3) and (11, 3). `onset_shift_s` defaults to 1105/48000 s; pass 0 or 576/48000 to change it.
- Drift: `drift_correction="system"` (`DRIFT_APPLIED_PPM`: NeuroScan 76.8, Neuracle 0), applied by `crop_on_audio_clock`. `None` disables it.
- Labels: sub-25 day 3 is kept with sidecar `quality: "suspect: ..."`; the corrected sessions are labelled `quality: "corrected: ..."`.
- Who decided:
  - the onset shift, drift scheme and session offsets: the coordinator, 2026-11-22 ("user asleep; revisit");
  - keeping 76.8 ppm and documenting the DNN offset only: the user, 2026-11-22;
  - grade **poor**: accepted by the user on 2026-11-24.

## 7. Caveats
- Circularity: B, C, the session offsets and the DNN latency are estimated from the EEG they would correct. The session offsets are checked by a LOTO model on the same data.
- The 23.02 ms shift, the trigger-to-sound latency and its dependence on the system cannot be verified (no stimtrack).
- Markers and DNN disagree on the NeuroScan drift: A's lower CI bound (68.7) lies above B's upper bound (56.5). The validation has no power to decide between them.
- `notes.md` says all 17 sub-01 day-3 trials peak at -12.63..-12.81 s. The saved scan (`decoder_scan_sub-01_day3.tsv`, ±60 s) has 9/17 there and 8 elsewhere. The pooled peak and the r after correction support the offset, but its per-trial consistency is weaker than stated.
- All tests ran on the pilot (12 subjects) before the 2026-11-25 restructure. The pilot copy is gone and the run-2 copy did not exist yet, so no test was repeated for this report.
- sub-09 day 3 has an unexplained DNN value (-152 ms), while its decoder scan peaks at 0.
- The moved scripts read deleted caches. `batch.sh`, the driver of the re-estimation, stays in `tmp/review`.
