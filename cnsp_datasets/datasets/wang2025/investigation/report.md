# wang2025: onsets.csv timeline ~0.18 s early with per-section spread; per-section DNN onsets applied (2026-11-22/29, written up 2026-11-29)

**Sign convention.** TRF match offset d (`docs/VALIDATION.md`): d > 0 = the wang2025 response comes d later than the
reference's, i.e. the onset used is early (the sound started after it). DNN offsets have the opposite sign (negative =
EEG late); `onset_shift_s` = -DNN offset, > 0 = the sound started later than the onsets.csv onset.

**Summary.** Only the first ~10-min section of each session has a trigger in 20 of 26 recordings (`S 11`; six have
`S 31`-`S 34`, with `S 34` ~0.95 s late); the other sections are placed on a timeline from the first marker, with the
section order (groups A/B) read from the EEG, and +164 ppm drift (EEG slope) is corrected. `alignment/onsets.csv` is
not at fault: its rules (`alignment/onsets.py`) rebuild all 101 rows within 1 ms. But with those onsets the 1-15 Hz
TRF matches fuglsang2018 (hardware triggers) at **+180 ms [172, 180]**: the sound started ~0.18 s after the onsets, and
the offset **varies per section** (SD ~50 ms within and between subjects; DNN offsets of positions 2-4 correlate across
subjects, rho 0.74-0.80, the triggered position 1 does not). Per-section DNN onsets (`alignment/dnn_onsets.csv`,
median shift +0.197 s) are applied by default since 2026-11-29 (user decision): the grand TRF match rises from
**r 0.49 to 0.67** at -8 ms, while a constant +0.19 s only moves it (r 0.48). Pilot with the new default (3 subjects):
match 0 ms, r 0.61, N1 at 94 ms. Four sections have weak DNN lag scans (z < 2) and are applied as given; a
subject-median fallback for them is the user's pending decision. The correction is estimated from the EEG it
corrects. Grade poor.

## 1. Question
1. Why does the low-tier TRF peak at ~250 ms with a single broad lobe (BAD-FIT), and is `onsets.csv` wrong?
2. Is the offset of the shipped-trigger/timeline onsets constant, and can it be corrected so that the data are usable
   for latency and higher-band analyses?

## 2. Data
- OpenNeuro ds005345 (Le Petit Prince multi-talker, EEG part): 26 recordings, 4 sections of ~10 min each (2 mixed
  talker, 2 single talker), 101 trials; BrainVision 64 ch at 500 Hz (10 recordings with 31 dead channels).
- Run-2 copy with the onsets.csv onsets (`onset="none"`, +164 ppm): `tmp/review/wang2025/run2/standardised_shipped_onsets`
  and its validation `run2/validation_shipped_onsets`.
- Investigation caches and results (1-15 Hz, 128 Hz): `tmp/review/wang2025/investigation/` (`inv.json`,
  `consistency.json`, `match_vs_dnn.json`, `apply_test.json`, `onsets_recon.csv`); DNN per section:
  `tmp/review/wang2025/dnn_drift/per_trial.json` (= `alignment/dnn_onsets.csv`).
- Pilot with `onset="dnn"` (sub-01..03, 12 trials): `tmp/review/wang2025/run2/pilot_dnn_onsets`, check in
  `run2/pilot_check/`.
- Reference: fuglsang2018 (6 subjects, hardware triggers verified against a stimtrack; leave-one-subject-out
  calibration -8..+16 ms).

## 3. Method
Scripts in `data_campaign/scripts/investigation/` (`wang2025_*.py` moved from `tmp/review/scripts/investigation/` and
`tmp/review/scripts/dataset_defaults/`, paths via `paths.py`; they use `inv_lib.py` and the caches of
`extract_multi.py`). The table generators are in `cnsp_datasets/datasets/wang2025/alignment/`.
1. Rebuild of onsets.csv from the `.vmrk` markers and the rules of notes §6: `wang2025_onsets_recon.py`.
2. 1-15 Hz multichannel TRF match against fuglsang2018 (Fz FCz Cz FC1 FC2 cluster, average reference), pooled, per
   position, onset source, condition, per section (60-s segments, segment bootstrap) and per 60-s segment within
   sections: `wang2025_inv.py`, figures `wang2025_plot.py`.
3. Per-section TRF match vs per-section DNN offsets: `wang2025_vs_dnn.py`; cross-position correlation of the DNN
   offsets: `wang2025_consistency.py`.
4. Correction variants (shipped; constant +0.19 s; per-position median; per-section DNN), grand TRF match and GFP
   peak/mean: `wang2025_apply_test.py`.
5. Low-tier r vs global shift (0.5-8 Hz, causal model) per regressor: `wang2025_shift.py` (`shift_feats`).
6. DNN per section (accou2023 `fs128_1020-64_broadband`, lag scan +-0.5 s, 5-s windows, 1-s hop):
   `python -m cnsp_datasets.datasets.wang2025.alignment.dnn_onsets <standardised> <model.pt>`.
7. Pilot check (applied shifts vs table, shift measured pilot vs run-2 EEG, grand TRF, N1/P2):
   `wang2025_pilot_check.py <pilot standardised>`.
8. New (2026-11-29): weak sections and the fallback values:
   `python -I data_campaign/scripts/investigation/wang2025_weak_sections.py <out.png>`.

## 4. Results
### 4.1 onsets.csv is reproduced; the offset is large
- `wang2025_onsets_recon.py`: all 101 rows within 1 ms of `alignment/onsets.csv`.
- Pooled TRF match: **+180 ms [172, 180]**. Per position: 1 (trigger) +180 [172, 188], 2 +242 [215, 258], 3 +164
  [156, 172], 4 +188 [131, 195]. By onset source: trigger +172, timeline +180; by condition: single-female +180,
  single-male +172, mixed +180. The DNN (2026-11-22) agrees: positions 1-4 at +198 / +247 / +163 / +186 ms.
- No residual drift after the +164 ppm correction: the pooled offset per 60-s segment is flat at ~170-190 ms in
  positions 3-4 (mixed positions noisier).
- Run-2 validation with these onsets: low tier passes (mean r 0.017, 11/25 subjects, coherence 20/26), TRF peak
  266 ms; the low tier cannot see the offset: the causal 0.5-8 Hz model absorbs it (r vs shift peaks at +5 ms for
  single sections, and a +190 ms shift leaves r unchanged, 0.0212 vs 0.0195).

![TRF offsets](trf_offsets.png)
*Left: 1-15 Hz fronto-central TRF per condition with the onsets.csv onsets vs fuglsang2018 and fuglsang2018 shifted by
+180 ms; middle: per-subject, per-section match offsets with segment-bootstrap CIs; right: pooled offset per 60-s
segment within sections: look at the wang2025 TRF following the shifted reference, the per-section scatter around
+180 ms, and the flat segment curves (no drift).*

![Low-tier r vs shift](r_vs_shift.png)
*0.5-8 Hz cross-validated r vs a global stimulus shift, single (left) and mixed (right) sections: look at the single
sections peaking at 0 with or without the +190 ms correction: the low tier cannot detect the offset.*

### 4.2 The offset varies per section
- Per-section TRF match (CI < 60 ms, n = 21) vs per-section DNN: within 40 ms in 81%, median difference -8 ms,
  residual SD 50 ms; e.g. sub-18 p3/p4 +16 / -8 ms, sub-02 +86 / +86 ms, sub-01 +180 / +195 ms.
- DNN positions 2-4 correlate across subjects (Spearman 0.74-0.80, p < 3e-5); position 1 does not (0.13-0.21; SD of
  the position-1 minus position-k difference ~130 ms). Between-subject SD of the mean 46 ms, within-subject SD 53 ms.
  Position 2 is ~60 ms later than position 1 on average.
- Interpretation: a software-trigger / audio-start latency of ~190 ms that differs per session, with the triggered
  first section differing from the timeline sections.

![Match vs DNN](match_vs_dnn.png)
*Left: per-section TRF match offset vs DNN offset (large dots: match CI < 60 ms); right: per subject, DNN per section
(grey) and tight TRF matches (blue): look at the large dots on the identity line and the subject medians spread from
78 to 278 ms.*

### 4.3 What a correction does
- Apply test, all 26 subjects, grand 1-15 Hz TRF vs fuglsang2018: onsets.csv match **+172 ms, r 0.49**; constant
  +0.19 s -16 ms, r 0.48; per-position median -8 ms, r 0.50; **per-section DNN -8 ms, r 0.67**, GFP peak/mean 4.3 vs
  2.7, with a sharp P1 / N1 (~90 ms) / P2.
- Pilot with `onset="dnn"` (sub-01..03): sidecar `onset_correction_s` equals the table in all 12 trials; the shift
  measured from the data equals it within 0.9 ms (one sample); grand TRF match: onsets.csv +180 ms r 0.52, pilot
  **0 ms r 0.61**; N1 94 ms (fuglsang2018 86 ms), P2 156 ms (vs a P2-like peak at 227 ms with onsets.csv).

![Correction variants](apply_test.png)
*Left: grand fronto-central 1-15 Hz TRF for the four variants and fuglsang2018; right: correlation with the reference
TRF vs shift: look at only the per-section DNN variant (orange) reaching a sharp N1/P2 and r 0.67 at ~0 ms, while the
constant and per-position shifts only move the broad waveform.*

![Pilot check](pilot_trf_onsets.png)
*Pilot subjects 1-3: TRF with onsets.csv (blue), the run-2 copy re-paired by the table (dashed) and the pilot with
`onset="dnn"` (green) vs fuglsang2018 (dotted); match curves; applied vs measured shift per section: look at the pilot
on top of the re-paired copy, aligned with the reference, and the shifts on the identity line.*

### 4.4 Weak sections
- `dnn_onsets.csv`: shift median 0.197 s, mean 0.184, IQR 0.163-0.228, range -0.310..+0.361 s; z median 3.44, 28 of
  101 sections below z 3, **4 below z 2**:

  | section | z | applied | subject-median fallback (other positions 2-4, z >= 2) |
  |---|---|---|---|
  | sub-05 p3 | 1.59 | +0.112 s | +0.178 s |
  | sub-08 p1 | 1.77 | **-0.310 s** (the only negative shift) | +0.235 s |
  | sub-08 p2 | 1.92 | +0.361 s (the largest) | +0.235 s |
  | sub-11 p2 | 1.53 | +0.211 s | +0.065 s |

- All four are applied as given, as in the tested correction. sub-08 p1 is opposite in sign to its other sections and
  most likely wrong; for position 1 the fallback is itself questionable, since position 1 does not correlate with
  positions 2-4.

![Weak sections](weak_sections.png)
*Left: applied onset shift per section by position, coloured by the DNN lag-scan z (grey lines: subjects; red
circles: z < 2; red crosses: the subject-median fallback); right: z of all 101 sections: look at the tight +0.2 s
cluster, sub-08 p1 far below it, and the fallback values next to the four weak sections.*

## 5. Alternatives considered
- **onsets.csv as is** (`onset="none"`): kept as the option; ~0.18 s late on average with a ~50 ms per-section spread
  that smears the TRF.
- **Constant +0.19 s or per-position medians**: fix the mean latency only (r 0.48 / 0.50), not the smearing.
- **`S 34` as the position-4 onset**: rejected (~0.95 s after the sound onset).
- **Subject-median fallback for weak sections** (the investigation's proposal): not implemented; not part of the
  tested correction; pending user decision.
- **Per-subject drift**: too noisy (+-50 ppm); the pooled +164 ppm stands.

## 6. Decision
- Default `onset="dnn"`: onset = onsets.csv `onset_s` + `onset_correction_s` (the table's `onset_shift_s`), with the
  +164 ppm drift corrected from there; sidecar `alignment_method` `dnn`, `onset_s`, `onset_source`,
  `onset_correction_s`, `onset_correction_method`, `dnn_offset_ms`, `dnn_z`. `onset="none"` gives the onsets.csv onsets
  (`sw_trigger` / `onset_only`).
- Decided by the user 2026-11-29 (notes §16; the docs/ALIGNMENT.md exception for datasets unusable without a
  brain-based alignment, as li2025, chen2026, hassan2026); grade **poor** (unchanged, accepted 2026-11-24).

## 7. Caveats
- Circularity: the shifts come from the EEG they correct (accou2023 DNN); they are judged by a different model (TRF
  match to fuglsang2018), but part of the sharpening (r 0.48 -> 0.67) can be template fitting. The cross-method
  agreement and the correlation across independently estimated sections argue that the variation is real.
- The shifts include any response-latency difference to accou2023 (competing speech ~15-45 ms later); the corrected
  data are aligned to a clean-speech reference, not to the sound.
- The four weak sections (z < 2) are applied as given; sub-08 p1 (-0.310 s) is very likely wrong. The fallback is the
  user's pending decision.
- The run-2 re-standardisation with DNN onsets is queued; only the 3-subject pilot has been checked. No validation of
  the full corrected dataset exists yet.
- `wang2025_pilot_check.py` reads `run2/standardised`, now renamed `run2/standardised_shipped_onsets` (script kept
  unchanged). The script of the 2026-11-22 DNN check was not kept; its values equal `dnn_onsets.csv` to 0.0 ms.
- The A/B section order and the attended talker in mixed sections come from EEG analyses or are unknown (notes §3).
