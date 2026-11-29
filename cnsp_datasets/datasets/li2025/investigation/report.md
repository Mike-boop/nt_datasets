# li2025: brain-based per-subject onset delays and drift (2026-11-23/24, run-2 check 2026-11-28)

**Sign convention.** Delay = how long after the shipped first sample (the video start trigger) the sound starts;
d > 0 in a match = the response comes later than the template's (`docs/VALIDATION.md`). Drift (`alignment/drift.py`,
`standardise/clock.py`): > 0 = the MEG clock runs fast, the delay grows with time; -16.7 ppm = the delay shrinks by
~25 ms over the 1519 s session.

**Summary.** Each OPM-MEG recording starts at a video start trigger, with no audio copy or end trigger; the envelope
TRF peaks ~0.5-0.9 s late, so the sound starts well after the trigger. The adaptor crops each recording at a
per-subject brain-based delay (0.39-1.26 s, `alignment/onset.csv`) and corrects a pooled brain-based drift of
-16.7 ppm, both by default (`onset="group"` / `"none"`, `drift_ppm=0` undo them). With them the TRF peaks at 94 / 78 ms
in the two recording groups and the run-2 offset against the hardware-aligned MEG template schueller2024 is -14 ms
(CI -36..+1). Grade poor (circular).

## 1. Question
The release (OPM-MEG, 1000 Hz, 30 participants watching a 1519 s video) has one STI1 sample at sample 0 per file
(code 6; sub-49 code 1; sub-40 none), and every file is cut to 1519.001 s. Trigger type and audio latency are not
documented. With the shipped onset the 0.5-8 Hz TRF peaks at the window edge (0.48 s). When does the sound start,
per subject, and does the delay drift over the session?

## 2. Data
- Download (`ds` v1.0.5, `task-baba`), 30 subjects; sub-54 truncated at 698 s (upstream issue).
- Analyses read the download through the adaptor with `onset="none"`, `drift_ppm=0`; HFC (order 1) and a 0.1 Hz
  high-pass on the whole recording, 0.5-8 Hz envelope and MEG at 64 Hz (validation only; stored data stay raw).
- Two recording groups with different spectra: A = sub-31..47 (17), B = sub-48..60 (13).
- Template: group A's own corrected TRF (circular); for the run-2 check the validator's MEG template schueller2024
  (hardware-verified onsets).

## 3. Method
Code in `alignment/` (README there; reproducible from the download) and, for the validations,
`data_campaign/scripts/investigation/li2025_*.py`. `M=cnsp_datasets.datasets.li2025.alignment`.
1. Population TRF over lags -1.5..+1.5 s with 50 circular-shift nulls: `python -m $M.poptrf <download> <out> 0,0`.
2. Group B matched to group A's corrected TRF (space-time r over -0.2..0.6 s, 58 channels, bootstrap):
   `python -m $M.trf_weights ...`, `python -m $M.match_groups ...`.
3. Per-subject delays: whole-recording TRF (lags -1.5..+2.5 s) matched to group A's corrected template, search
   0..1.9 s, parabolic refinement; five parts matched within ±0.3 s of it (MAD check); fallback to the group delay if
   r < 0.15 or parts MAD > 50 ms; `onset_ambiguous` if a second peak > 100 ms away comes within 0.15 of r; group A
   also against a leave-one-subject-out template: `python -m $M.subject_delays ...` → `onset.csv`.
4. Held-out test: delays from parts 1,3,5 scored on parts 2,4 (low tier) and the reverse: `python -m $M.heldout ...`
   (run as `li2025_heldout_validate.py`, the same code).
5. Drift: part delays relative to each subject's delay, pooled Theil-Sen and OLS with subject bootstrap:
   `python -m $M.drift <part_delays.json> <out>`; check on the corrected data: `python -I li2025_drift_check.py`.
6. Validation of each variant on 6 × 250 s segments per recording (`python -I li2025_validate.py <standardised> <out>
   <prep>`; comparisons `li2025_compare_runs.py`); run 2 on the default.

## 4. Results
### 4.1 The sound starts ~0.4-0.9 s after the trigger, differently in the two groups
- Population TRF GFP peaks at +0.92 s (2.1× the null median); group A +0.922 s, group B ~+0.5-0.66 s (less sharp).
- Group A delayed by 0.80 s: TRF peaks at +94 / +250 ms with right temporal / posterior topographies. Group B: the
  best match to A's corrected TRF is 0.44 s (r 0.60; bootstrap CI 0.41-0.80 s, skewed); adopted group delay 0.42 s;
  a component at ~-40 ms remains (possibly visual).

![Population TRF per group](poptrf_groups.png)
*0.5-8 Hz TRF GFP / null median against lag from the shipped onset, per recording group: look at group A's peak at
+0.92 s and group B's earlier, broader activity (~0.5-0.66 s); nothing at the usual ~0.1 s.*

![Group TRFs before and after](butterfly_topo.png)
*Group-average TRFs (63 magnetometers) uncorrected and with group delays (A 0.80 s, B 0.55 s, the first B estimate):
look at A's +94 / +250 ms components with auditory topographies after the shift, and B's -141 ms component that
showed 0.55 s overshoots (adopted 0.42 s).*

### 4.2 Per subject, the delay varies (0.39-1.26 s)
- 28 subjects with their own delay; fallbacks sub-37 (r 0.26, parts MAD 62 ms) and sub-40 (r 0.16, MAD 118 ms) keep
  0.80 s. Ambiguous (second peak within 0.15 of r): sub-33, 39, 47, 53, 55.
- Group A mostly 0.75-0.82 s, but sub-35 1.256 s, sub-36 0.888, sub-47 0.977, sub-43 0.493 s; group B mostly
  0.39-0.55 s, but sub-48 0.840, sub-49 0.798, sub-60 0.774 s. So the delay is per subject, not per spectral group.
- LOSO vs full template (group A, non-fallback): within 25 ms for 12/15; sub-31 -50, sub-33 -125, sub-39 +133 ms
  (second peaks).
- Held-out (parts 2,4 scored with delays from 1,3,5): mean r shipped 0.0001, group 0.0165, per subject 0.0180
  (better than group in 17/29, group B 10/12; LOSO template 0.0180); reverse direction 0.0087 / 0.0186 / 0.0190
  (9/29). The misaligned subjects gain every time (sub-48 0.0154 → 0.0277, sub-49 0.0177 → 0.0250). Across all
  subjects the gain is not significant (Wilcoxon p 0.05 and 0.87): most group-A delays move < 50 ms.

![Per-subject delays](subject_delays.png)
*Match r against delay per subject (black: whole recording; grey: five parts; green: LOSO template; blue: adopted;
red: fallback; dotted: group delay): look at the single clear peaks, the parts agreeing with them, and subjects far
from their group delay (sub-35, 43, 48, 49, 60).*

### 4.3 Drift: -16.7 ppm (Theil-Sen), applied
- Part delays relative to each subject's delay (28 non-fallback subjects, 137 parts): Theil-Sen **-16.7 ppm (95% CI
  -27.4..-9.5)**; OLS -28.7 (-49.9..-8.0), driven by far parts (sub-50/52/53's later first parts); without
  sub-50/52/53 OLS -16.3 (-34.1..+1.5), Theil-Sen -12.5 (-19.4..-5.8). Group A Theil-Sen -11.0, group B -27.9 ppm.
- Check on the drift-corrected recordings: pooled Theil-Sen -0.9 ppm (before -16.7), OLS -10.5 (before -28.7); per
  subject the slope rises by a median 16.9 ppm. sub-53 switches to its second peak (0.429 → 0.553 s).

![Drift](drift.png)
*Part delay minus whole-recording delay against part centre, pooled and per group (left; the legend shows OLS), and
per-subject slopes (right): look at the shallow common decline (~-17 ppm Theil-Sen) and the noisy subjects; the
figure predates the decision (its title says "not applied").*

### 4.4 Validation of the variants
| run | mean r | subjects sig. | TRF peak |
|---|---|---|---|
| shipped onset | 0.0113 | 67% | 0.48 s (window edge) |
| group delays (0.80 / 0.42 s) | 0.0236 | 90% | 109 / 219 ms per group |
| per subject (v5) | 0.0241 | 87% | 94 / 78 ms |
| **per subject + drift (default)** | 0.0245 | 90% | 94 / 78 ms (max GFP / null 2.97 / 2.85) |
| control, stimulus +5 s | -0.0020 | 0% | - |
- Run 2 (default, standard validator settings): mean r 0.0176, 73% significant, tier low, TRF peak 94 ms; offset
  against schueller2024 (MEG, hardware-aligned) **-14 ms (95% CI -36..+1)**, median subject -16.5 ms (accou2023, EEG,
  indicative: +46 ms). The high-frequency tiers show a lag-0 artefact in every run including the +5 s control; no
  high-frequency response is claimed.

![Group TRFs before and after the correction](groups_before_after.png)
*Low-tier TRF GFP / null median per recording group, shipped onset (left) vs corrected with the group delays (right):
look at both groups rising to the window edge uncorrected, and peaking at plausible latencies after.*

![Validation, adaptor default](validation_default.png)
*Validation of the default (per-subject delays + drift): r per subject against the nulls and the 0.5-8 Hz TRF GFP:
look at the 94 ms peak well above the null band; the mlr/brainstem panels show no response.*

## 5. Alternatives considered
- **Shipped onset** (`onset="none"`): TRF at the window edge; unusable for TRF work. Kept as an option.
- **Group delays** (0.80 / 0.42 s; the default until 2026-11-23, now `onset="group"`): wrong by 0.3-0.4 s for
  sub-35, 43, 48, 49, 60; per subject wins held-out for these and is never clearly worse.
- **First shift sweep** (peak at -0.47 s in 29/30 subjects, near-singular fit): superseded; contradicted by the
  population TRF and segment validation.
- **Drift by OLS (-28.7 ppm) or no drift**: the user chose Theil-Sen (robust to the far parts); OLS kept in
  `drift_source`. The rule "apply only if the CI excludes 0 and |drift| > 20 ppm" is met by OLS, not by Theil-Sen;
  applied on the user's decision.
- **Audio-locked artefact as a timing marker**: none found (30-200 Hz, 45-55 Hz), so no precise onset is measurable.

## 6. Decision
- Default `onset="subject"` (`alignment/onset.csv`) with `drift_ppm=-16.7` folded into the crop (one quintic-spline
  resampling, crop anchored at the session midpoint); `alignment_method` brain_trf. `onset="group"`, `onset="none"`,
  `drift_ppm=0` restore the earlier variants. User decisions 2026-11-23 (group delays; per-subject delays after the
  held-out test; restricted part matching; "apply Theil-Sen").
- Grade **poor** (accepted 2026-11-24): no usable hardware timing; onsets and drift brain-based; low tier only.

## 7. Caveats
- Circular: delays and drift are estimated from the same MEG they correct, against group A's own template; LOSO and
  the held-out test reduce this, and the run-2 match to the independent schueller2024 template (-14 ms) supports the
  absolute latency, but nothing hardware-based exists.
- Uncertainty per subject ~±50 ms (assumes a ~0.1 s envelope-TRF peak); ambiguous subjects (sub-33, 39, 47, 53, 55)
  have a second candidate within 0.1-1.3 s; sub-37/40 fall back to the group delay.
- A latency change of the response over the session (adaptation) would look like drift; the -16.7 ppm (~25 ms over
  the session) is within what that could produce.
- **Open item:** the run-2 validator's within-trial drift on the corrected data is -92 ppm (median of 25 subjects,
  95% CI -128..-19; per-subject SE 35-1900 ppm), while the direct check (4.3) gives -0.9 ppm and the v6 validation
  +8.7 ppm. The run-2 estimate uses noisy 0.5-8 Hz segment offsets (jitter SD 110 ms) and a different preprocessing
  (no HFC); it does not by itself contradict the applied correction, but it is not resolved.
- The held-out test ran with the narrow search window (0..0.906 s) and was not repeated for the wide one.
- Group B keeps a ~-40 ms component; whether it is visual (the stimulus is a video) is open.
- Validation scripts (`li2025_validate.py`, `li2025_drift_check.py`, `li2025_compare_runs.py`) were moved here from
  `tmp/review/scripts/`; the other exploratory scripts there (survey, shift sweep, artefact) are not.
