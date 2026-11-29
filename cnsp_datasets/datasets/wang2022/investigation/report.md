# wang2022: onset Beg + 18.5 ms and +500 ppm drift, both read from the MEG (2026-11-22, written up 2026-11-29)

**Sign convention.** Onset = STI101 Beg trigger + delay (> 0: the sound starts after the trigger). Drift d (ppm) > 0:
the MEG clock runs fast against the audio clock, so story time tau maps to MEG time onset + tau (1 + d). TRF lags
> 0: the MEG follows the envelope (`docs/VALIDATION.md`).

**Summary.** wang2022 (TRIUX MEG, Chinese stories, 6 of 12 subjects downloaded and standardised, 357 runs) has
software TTL triggers (Beg / End), the authors' sound-sensor delay of 39.5 ms (paper; commented out in their code)
and no audio copy. Two corrections come from the data. (1) **Drift +500 ppm**: the Beg-End intervals grow against
the wav durations by 486 ppm (360 runs; per-story CI 420-535, because the residual is per story), and the
envelope-MEG response peaks at 498-510 ppm in the four strong subjects (pooled **503 ppm, 95% CI 495-510**);
without it the response latency drifts by ~150 ms over a story and the score falls to 0.35-0.45 of its peak. Same
size as the audio-copy-measured TRIUX drifts of habersetzer2025 (+485) and yang2026 (+538). (2) **Onset Beg +
18.5 ms instead of + 39.5 ms**: with the paper's delay, the 30-250 Hz TRF has a sharp peak at **-21 ms in all six
subjects** (7-15x the null), before any possible response; read as an artefact time-locked to the audio (earphone
transducer pickup), the sound starts 21 ms earlier. On sub-01 (15 trials) the new onset moves that peak to 0 ms and
lifts the 30-250 Hz SNR from 0.61 to 1.71 (p 0.01). Both are applied by default (user decision 2026-11-22). The
stored standardised data and the full validation (tier mlr) used the old onset and were not re-run. Grade poor.

## 1. Question
1. Beg-End trigger intervals exceed the wav durations by an amount that grows with story length: is there clock
   drift between the MEG and the sound card, how much, and does a single value fit every subject?
2. The full validation (old onset Beg + 39.5 ms, +500 ppm) passed the mlr tier but showed a 30-250 Hz TRF spike at
   about -22 ms, inside the noise window. What is it, and is the onset right?

## 2. Data
- OpenNeuro ds004078 (wang2022), pilot download sub-01..06 (MEG only, 360 FIFs; the authors' tSSS applied; sub-06
  runs 58-60 are copies of sub-05's and skipped). Deleted from tmp after standardisation.
- Explorer caches: MEG 1-20 Hz at 100 Hz per run (`cache_runs.py`), all 306 channels z-scored.
- Standardised pilot (2026-11-22, old onset, +500 ppm): sub-01..06, 357 trials, 30.13 h; validated on 102
  magnetometers. Deleted; no run-2 copy exists (the full 12-subject set is not downloaded).
- References: habersetzer2025 and yang2026 (TRIUX, drift from an audio copy).

## 3. Method
Scripts in `data_campaign/scripts/investigation/wang2022_*.py` (moved from `tmp/review/wang2022/{scripts,std_scripts}`
and `tmp/review/scripts/meg/`, paths replaced by `paths.R` / `paths.REPO`, `FlatSourceV1` by `open_source`); they
read the deleted download and caches.
1. Trigger durations: `wang2022_events_table.py` (Beg/End from STI101 per run, error = (End - Beg) - wav duration),
   fit error = drift x length + c, per subject and on per-story medians with a bootstrap over stories.
2. Drift from the MEG: `wang2022_cache_runs.py`, then `wang2022_drift_scan.py`: story time mapped to MEG time Beg +
   39.5 ms + tau (1 + d), d = -400..1400 ppm (100 ppm steps), full-run envelope (1-20 Hz, 100 Hz) vs all 306
   channels, score = GFP^2 peak at 0-400 ms minus floor, normalised per run; quadratic peak (200-800 ppm), bootstrap
   over runs (per subject) or stories (pooled): `wang2022_scan_summary.py drift_scan_sub*.csv`. Fine grid 400-600 ppm
   on sub-01: `wang2022_drift_fine.py`. The same scan scores each run against other stories (mapping check).
3. Latency vs story time, with and without drift: `wang2022_lag_by_time.py` (GFP^2 per 100-s block); after
   standardisation `wang2022_latency_check.py` (the same on the adaptor output).
4. Where the per-story trigger residual sits (Beg or End): `wang2022_story_lag.py`, `wang2022_story_lag_summary.py`
   (per-story response lag vs the residual).
5. Validation: `wang2022_validate.py` (repository validator, low / mlr / brainstem on magnetometers, backward model
   and lag sweep), `wang2022_summary.py`, `wang2022_figures.py`.
6. Onset check with Beg + 18.5 ms on sub-01 (15 trials, 30-60 and 30-250 Hz TRFs): an interactive run; its script
   was not kept (Caveats).
7. Figure from the saved tables: `python -I wang2022_plot.py <R>/wang2022 <out.png>`.

## 4. Results
### 4.1 Drift: ~500 ppm
- Triggers (360 runs): **486.4 ppm**, intercept -177 ms, residual SD 8.6 ms; per subject 480.7-491.6 ppm. The
  residual is per story (SD within a story across subjects 0.5 ms), so n = 60 stories: per-story medians 482.1 ppm,
  **95% CI 420-535**. The -177 ms intercept is on the End side (End follows `GetStatus.Active`, which drops before the
  last buffer has played; inferred).
- MEG scan, per subject: sub-01 498 (95% CI 488-508), sub-02 498 (489-506), sub-03 510 (496-526), sub-04 464
  (426-510), sub-05 507 (500-515), sub-06 391 (287-455; flat curve). Pooled: **503.0 ppm (495-510)** for sub-01, 02,
  03, 05; 492.3 (484-501) with all six. Fine grid (sub-01): 497 (485-510). At d = 0 the score is 0.35-0.45 of the
  peak.
- Latency per 100-s block (0-100 / 100-200 / 200-300 / 300-410 s), d = 0 vs 486 ppm: sub-01 136 / 187 / 237 / 275 vs
  110 / 113 / 116 / 113 ms; sub-02 144 / 196 / 244 / 291 vs 121 / 122 / 124 / 127; sub-03 153 / 199 / 250 / 283 vs
  128 / 126 / 130 / 126; sub-05 159 / 211 / 257 / 303 vs 130 / 136 / 138 / 140. Uncorrected the latency grows by
  ~150 ms (486 ppm x 305 s = 148 ms); corrected it is flat to 3-10 ms. After standardisation (+500 ppm): sub-01
  105-108 ms, sub-02 116-117 ms over all blocks.
- Mapping run N = story N confirmed by the same scan (own story wins in 60/60 runs of sub-01, 02, 03, 05).

![Drift scan and trigger fit](drift_scan_and_triggers.png)
*Left: envelope-MEG score against the assumed drift, own story, mean over runs per subject: look at the sharp common
peak at ~500 ppm in sub-01, 02, 03, 05 and the flat curves of the weak sub-04 and sub-06. Right: trigger interval
error against story length (sub-06's duplicate runs dropped, hence 484 ppm here vs 486 with them): look at the
slope and the per-story clusters (residual shared by all subjects).*

![Latency vs story time](lag_by_time.png)
*Envelope GFP^2 against lag per 100-s story block, per subject, without (left) and with 486 ppm drift correction
(right): look at the peak sliding from ~140 to ~290 ms through the story without correction and staying at
110-140 ms with it.*

### 4.2 The Beg trigger is consistent; the residual is End-side
- Per-story response lag (pooled over subjects): median 124 ms, SD 4.7 ms across 60 stories; it does not follow the
  per-story trigger residual (slope 0.03 ms/ms, SE ~0.07, r 0.06). Runs with ~10 ms trigger steps show no lag shift.
  So Beg is consistent across stories to ~5 ms and between subjects to < 1 ms.

### 4.3 Onset: the -21 ms 30-250 Hz peak
- Full validation with Beg + 39.5 ms (6 subjects, 357 trials, magnetometers): low tier r 0.043-0.073, backward r
  0.28-0.44, lag sweep peak 0 s in every subject (64 Hz resolution); mlr SNR 1.46-3.40 (p 0.0099 each, peaks
  +14..+31 ms); brainstem SNR 0.37-0.88 (fail). The 30-250 Hz TRF maximum is at **-21 ms in all six subjects**
  (7.1-15.1x the median null), i.e. 21 ms before the sound as placed.
- Read as an artefact at zero lag (electrical/magnetic pickup from the earphone transducers, which coincides with
  the electrical audio signal), the sound reaches the transducer 21 ms before Beg + 39.5 ms, i.e. at **Beg +
  18.5 ms**.
- Check on sub-01, 15 trials, Beg + 18.5 ms: 30-250 Hz peak at +0 ms (7.6x; largest pre-stimulus value 1.9x at
  -20 ms), **SNR 1.71, p 0.01** (was 0.61); 30-60 Hz peak +36 ms (3.8x), SNR 2.59, p 0.01.

![Validation with the old onset](validation_old_onset.png)
*Validator, 6 subjects, old onset (Beg + 39.5 ms, +500 ppm): low-tier r per subject, 0.5-8 Hz TRF, 30-60 Hz TRF and
30-250 Hz TRF: look at the 30-250 Hz spike at about -22 ms inside the noise window, the observation that moved the
onset; the 30-60 Hz peaks (+4..+27 ms here) shift 21 ms later with the new onset.*

## 5. Alternatives considered
- **No drift correction**: rejected; the response smears by ~0.2 s at the end of a 400 s story and the score drops to
  0.35-0.45 of its peak.
- **Trigger-derived drift (486 ppm)**: within the MEG estimate's range but less precise (CI 420-535); the choice
  between 486 and 503 changes the end of a 400 s story by 7 ms.
- **Per-subject drift**: rejected; unreliable for sub-04 and sub-06 (flat curves), and one sound card and MEG were
  used throughout.
- **Onset Beg + 39.5 ms (paper)**: the default until 2026-11-22; replaced because it puts a stimulus-locked peak
  21 ms before the sound in every subject.
- **Onset Beg + 18.5 ms + an earphone tube delay**: not added; the tube length is unknown, and whether the 39.5 ms
  "with a sound sensor" included the tube is not stated.
- **Reading the -21 ms peak as a neural response**: rejected; nothing neural precedes the sound, and its sharpness
  (a few ms) and size (7-15x null, larger than the mlr peak) fit an artefact.

## 6. Decision
- Default: onset = first STI101 code 1 (from the first stored sample) + `SOUND_DELAY_MS` = **18.5 ms**; the paper's
  39.5 ms is kept as `paper_sound_delay_ms` in the provenance. Drift **+500 ppm** for every run
  (`drift_correction=500e-6`, `crop_on_audio_clock`, sfreq_out 1000); `drift_correction=None` turns the drift off.
  sub-06 runs 58-60 skipped; sub-08 run-16 and sub-09 run-7 Beg reconstructed from End.
- Drift: coordinator 2026-11-22 (notes §9.1); onset: the user, 2026-11-22 (notes §13). `validation_tier` mlr (from the
  old-onset validation).
- Grade **poor** (drift and onset correction both MEG-derived), accepted by the user 2026-11-24.

## 7. Caveats
- **The stored data and the full validation used the old onset** (Beg + 39.5 ms); the new onset was checked on
  sub-01 (15 trials) only, and that check's script was not kept. The data have not been re-standardised or
  re-validated since (no download left; the full 12-subject set was never downloaded). Brainstem may pass after a
  re-run; until then the tier is mlr.
- Circular: both corrections are estimated from the same MEG they correct. The drift agrees with the independent
  trigger fit (486, CI 420-535) and with other TRIUX setups; the onset rests on one interpretation of the -21 ms
  peak (an audio-locked artefact) and has no independent check (no audio copy).
- If the artefact comes from the transducer and the sound travels through a tube to the ear, the acoustic onset is
  later than Beg + 18.5 ms by the tube delay (unknown; a few ms per metre). The default leaves it out; latency
  analyses should allow for it.
- **No adaptor option undoes the onset correction**: `SOUND_DELAY_MS` is a module constant (only the drift has an
  option), whereas `docs/ALIGNMENT.md` asks for an option that turns a brain-based correction off. A user who wants
  the paper's 39.5 ms must shift the trials by 21 ms. Not changed here (adaptor out of scope).
- sub-04 and sub-06 track weakly; they get the dataset drift without a usable own estimate.
