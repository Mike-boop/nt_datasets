# Offset check: multichannel 1-15 Hz TRF template (`trf`) vs the 0.5-8 Hz GFP curve (2026-11-29)

**Sign throughout:** + = the response comes later than in the reference = the stated onsets are early (as in
`docs/VALIDATION.md`). DNN offsets (`data_campaign/scripts/dnn_offsets.py`) use the opposite sign and are flipped
here.

Code: `cnsp_datasets/validate/offset.py` (`TRF`, `TRUST`, `trf_offsets`, `trust`), branch `phase-offsets`
(study commits e031672, 47b137f); method in `docs/VALIDATION.md` item 7. Scripts:
`data_campaign/scripts/investigation/offset_check/`. Outputs were written to the scratch root (`paths.R`,
`phase_offsets/`), which is not kept; the numbers below and the figures in this folder are the record.

## Question
The validator's EEG offset (0.5-8 Hz envelope TRF, GFP curve matched against the accou2023 template) raised alarms
on hardware-aligned datasets (+29 to +89 ms, or -61 ms) and missed or clipped known offsets (das2019 at its search
edge, +97 ms). Is a multichannel 1-15 Hz TRF match against a hardware-aligned template good enough to be the
default EEG offset check, and when can its estimate be trusted?

## Data
- **Method study** (2026-11-28/29): hardware-aligned accou2023 (20-subject pilot), fuglsang2018 (18) and etard2019
  (20) as templates and truth (0); das2019 and li2022 held out.
- **Utility study** (2026-11-29): `--update-offset` on copies of the run-2 `validation.json` of 15 EEG datasets
  (the run-2 standardised copies), against the `eeg_hw` template (accou2023 + fuglsang2018 + etard2019,
  `validate/templates.json`). Old = run-2 0.5-8 Hz GFP vs accou2023.
- Truths: 0 by hardware or triggers for the controls; das2019, peng2026 and wang2025 from the accou2023-trained DNN
  (`data_campaign/scripts/dnn_offsets.py`); hassan2026 and li2022 after their DNN corrections (circular).

## Method
- **Method study**: `extract_pw.py <dataset> <dir> [--adaptor]` caches each subject's 128 Hz EEG and envelope;
  `compute_stats.py` -> `analyse.py 1-15` / `analyse.py 0.5-8` compare envelope, phase-only and PSD-whitened
  regressors and the multichannel vs GFP match (leave one subject out, LOSO; leave one dataset out, LODO; subject
  bootstrap; synthetic delay recovery); `plot.py` draws the figures.
- **Utility study**: `CNSP_REVIEW=<scratch> run_utility.sh <dataset> ...` (runs `python -m cnsp_datasets.validate
  <d> --standardised-dir <run2/standardised> --picks eeg --reference average --json <copy> --update-offset` via
  `val.py`); `utility_analyse.py` (table, overview, calibration, per-subject figures); `utility_waveforms.py`
  (fronto-central waveforms).
- The check itself: `docs/VALIDATION.md` item 7.

## Verdict
- **Use it as the default EEG offset check, and report each estimate with a trust label.** The 0.5-8 Hz GFP offset
  should not be used for EEG.
- On the hardware/trigger-aligned controls the new check produced **no false alarms**: 8 controls not in the
  template, all trusted estimates within -15..+4 ms of 0. The old check raised five alarms (+29 to +89 ms, or
  -61 ms) on the same datasets.
- It **recovered the known offsets with the right sign and size**: das2019 +80 ms (DNN +81.5); peng2026 +23 ms
  (DNN +25..+32); wang2025 +175 ms (DNN about +190; labelled inconclusive). The old check put das2019 at its search
  edge (+97), missed peng2026 (-8) and gave no value for wang2025 (edge).
- **Resolution is about ±15 ms.** Correctly aligned datasets scatter by that much (hassan2026 -12, li2022 -13,
  diliberto2020 -15, broderick2019 -10 ms), so a trusted |offset| ≤ 20 ms means "no evidence of an offset", not 0.
- **Cost:** 2-12 CPU-min per dataset (median about 4.5) with `--update-offset`. Wall time was dominated by NFS
  reading: 7 min to 1.5 h on a heavily loaded filesystem. Inside a full validation the data are already loaded.
  The method does not apply to around-ear montages: zhang2025 (16 cEEGrid channels) is not estimable, and the
  check read 1.5 h of data before finding that out; the validator now decides this from the sidecars first.

## Trust rule (implemented as `offset.TRUST`, `offset.trust`)
- **Dataset level: the value is trusted** if pooled match r ≥ 0.6, the 95 % bootstrap CI is ≤ 30 ms wide, and
  `frac_boot_jump` ≤ 0.05. Every trusted estimate was within 15 ms of its truth or expectation (13 datasets incl.
  3 templates).
- **Flag an offset** when a trusted estimate has |pooled| > 20 ms: das2019, peng2026.
- **Otherwise the estimate is inconclusive**; report it, but do not act on it alone: brennan2018 (r 0.29, right
  value); wang2025 (r 0.44, CI 109 ms, right direction); jehn2025_ci (r 0.42, CI 192 ms, secondary 0.74);
  zhang2023 (CI 136 ms, subject IQR 287 ms); diliberto2023 (r 0.50, IQR 175 ms). A secondary/main ratio > 0.65 is a
  further warning of cycle ambiguity.
- **Subject level:** with r ≥ 0.5, 0 of 105 control/das2019 subjects were > 50 ms off (median 7 ms). Below 0.5,
  21-56 % were.
- **Signal quality alone does not decide.** The low-tier r does not separate trusted from inconclusive estimates:
  peng2026 (low r 0.0083) is trusted; jehn2025_ci (low r 0.055) is inconclusive. 26 scalp channels were enough
  (jehn2025_nh r 0.84, CI 8 ms). There are no data below 26; around-ear montages are not estimable.

## Results: utility study
New = pooled offset in ms [95 % CI], match r, bootstrap jump fraction.

| dataset | n | ch | new [CI] | r | jump | old | truth |
|---|---|---|---|---|---|---|---|
| weissbart2019 | 13 | 59 | −4 [−10, +2] | .79 | 0 | +29 | 0 |
| brennan2018 | 45 | 52 | −8 [−12, −4] | .29* | 0 | −14 | 0 |
| jehn2025_nh | 28 | 26 | −0 [−4, +4] | .84 | 0 | −3 | 0 |
| jehn2025_ci | 24 | 26 | +4 [−172, +20]* | .42* | .12 | −61 | 0 |
| broderick2019_nat | 19 | 64 | −10 [−14, −5] | .82 | 0 | +38 | 0 |
| fuglsang2020 | 44 | 64 | +2 [−1, +4] | .77 | 0 | +29 | 0 |
| diliberto2020 (music) | 19 | 64 | −15 [−20, −11] | .73 | 0 | +89 | 0 |
| das2019 | 16 | 64 | +80 [+76, +84] | .69 | 0 | +97 (edge) | +81.5 |
| wang2025 | 25 | 61 | +175 [+79, +188]* | .44* | .04 | edge | ~+190–201 |
| peng2026 | 29 | 61 | +23 [+18, +28] | .74 | 0 | −8 | +25..+32 |
| hassan2026 | 16 | 30 | −12 [−18, −7] | .73 | 0 | −30 | ~0 (circular) |
| li2022 | 17 | 60 | −13 [−20, −6] | .73 | 0 | edge | ~0 (circular) |
| zhang2023 | 20 | 28 | +102 [−17, +119]* | .50* | .03 | −72 | none |
| diliberto2023 | 61 | 48 | −103 [−139, −83] | .50* | .01 | −42 | unknown |
| zhang2025 | 66 | 16 (ear) | not estimable | | | +96 | none |

\* fails the trust rule. Template datasets (circular): accou2023 −0, fuglsang2018 −4, etard2019 +4.

![overview](overview.png)
*Pooled offset per dataset with its 95 % CI, new 1-15 Hz multichannel (blue) vs old 0.5-8 Hz GFP (orange), and
the independent or expected value (diamond). Look for: blue on the diamonds for controls and known offsets, orange
scattered by tens of ms.*

![calibration](calibration.png)
*Per subject: |offset - truth| against the subject's match r (left) and the fraction of subjects > 50 ms / > 25 ms
off per r bin (right; controls + das2019 binned). Look for: no subject > 50 ms off above r 0.5 (the subject-level
rule).*

![subjects_known](subjects_known.png)
*Per-subject `trf` offsets (dots, colour = match r) of the datasets with known offsets, against the per-subject DNN
truth (diamonds). Look for: das2019 subjects close to their DNN values; wang2025's wide spread.*

![waveforms](waveforms.png)
*Fronto-central 1-15 Hz TRF waveforms (subject means) of selected datasets vs the `eeg_hw` template. Look for: the
shifted but same-shaped das2019 and peng2026 responses, and the different shapes of jehn2025_ci and diliberto2023
(why they are inconclusive).*

### Answers
1. **Known offsets: found with the right sign and size**, within ±15 ms. das2019 +80 [+76, +84] vs DNN +81.5; per
   subject, the median |difference| from the per-subject DNN offsets is 7 ms (Spearman 0.46, n = 16). peng2026 +23
   [+18, +28] vs DNN +25..+32. wang2025 +175 vs about +190, with an IQR of 64 ms and Spearman 0.45 (p 0.03) against
   the DNN subject medians; the DNN's own within-subject SD is 55 ms, so the offset is not one number and
   "inconclusive" is the right label. DNN-corrected hassan2026 -12 and li2022 -13: no residual offset.
2. **False alarms on controls: none.** Trusted controls read -15..+4 ms; brennan2018 -8 (untrusted, but right);
   jehn2025_ci +4 (inconclusive). The old check claimed +29, +29, +38, +89 and -61 ms.
3. **Where it stops being trustworthy:** mismatched response shapes (cochlear-implant users; infants, and adults on
   0.1-8 Hz pre-filtered, spline-interpolated virtual electrodes in diliberto2023); offsets that vary per trial or
   section (wang2025; zhang2023 with 1-3 s per-pair errors); very weak subject TRFs (brennan2018: subject r median
   0.15).
4. **Grades: no change.** The flagged offsets were already known from separate DNN investigations; the new check
   would have found them at validation time. It removes the five old false alarms. **diliberto2023** at -103 [-139,
   -83] is inconclusive and probably a shape mismatch: the adult slow wave (trough 0, peak ~80, trough ~200 ms) fits
   at -96 or about +110 ms, secondary 0.72 (`waveforms.png`); a real adult offset is not excluded (the paper
   mentions trigger inconsistencies). zhang2023's +102 means nothing, but its fronto-central TRF shows the
   template's P1-N1-P2 at ~0 ms plus a second complex ~100 ms later: an unverified hint that the trials are a
   mixture.
5. **Default:** yes for EEG (`offset` in `checks.CHECKS`), with the trust label in
   `summary.offset.eeg.eeg_hw.trf`, the channel-mapping pre-check before loading the data, and the `low` GFP offset
   for MEG only.

## Alternatives considered (method study)
- Hardware-aligned datasets (accou2023, fuglsang2018, etard2019; truth 0) used as templates and tests; das2019 and
  li2022 held out.
- **Chosen** (1-15 Hz envelope regressor, multichannel match): LOSO median |err| 7.5 ms (5 % jumps); LODO 10.0 ms
  (12 %); pooled LODO error ≤ 6.9 ms; bootstrap CI width 14 ms; recovery jumps 0.05; das2019 +79.9 [+75, +85].
- **Former 0.5-8 Hz GFP check:** LOSO 51.8 ms (52 % jumps), LODO 29.2 ms (40 %), CI widths about 200 ms, das2019 CI
  [+10, +87]. The 0.5-8 Hz TRF rings at ~5 Hz, so its match is cycle-ambiguous; even the 0.5-8 Hz multichannel
  match put das2019 at the edge.
- **Phase-only / PSD-whitened regressors:** not better (LOSO 8.3 / 8.8, LODO 12.5 / 13.0 ms, 25 % jumps; etard2019
  LODO 84 / 119 ms). **GFP matching:** worse than multichannel in every band and with every regressor.
- Hardware datasets differ by ~10 ms (template pairs 2-12 ms): the floor for an absolute offset.

![recovery](recovery.png)
*Synthetic recovery: fraction of subjects off by > 50 ms (LOSO template) against an applied stimulus delay, per
band, regressor and match. Look for: the solid dark blue line (1-15 Hz, envelope, multichannel) lowest and flat.*

![templates_1-15](templates_1-15.png)
*1-15 Hz fronto-central TRFs (left) and GFPs (right) of the template datasets (thick) and others (dashed), for the
three regressors. Look for: the shared P1-N1-P2 shape of the hardware datasets, das2019 shifted ~80 ms later.*

## Decision
The `trf` offset is the default EEG offset check (user, 2026-11-29, after this study), reported with the trust
label (`trusted` / `inconclusive` / `not estimable`), `flag_offset` and the cycle-ambiguity warning; montages with
fewer than 8 channels mapping onto the template are "not estimable: montage" without reading the data. The 0.5-8
Hz GFP offset stays for MEG only. No grade changes.

## Caveats
- Template datasets (accou2023, fuglsang2018, etard2019) are in `eeg_hw`; their honest numbers are the earlier
  leave-one-out results (7.5 / 10 ms).
- No hardware non-zero truth: the das2019, peng2026 and wang2025 truths come from the accou2023-trained DNN run on
  the same EEG (accou2023 is also in the template, so a shared bias of a few ms cannot be excluded); wang2025's
  "+180" in its investigation report came from this TRF-match idea against fuglsang2018, a template member.
  hassan2026 and li2022 near 0 test consistency with the DNN, not accuracy. The only clean non-zero test is the
  synthetic recovery (`recovery.png`; 5 % jumps).
- Controls are 0 by hardware or triggers; real latency differences between datasets shift them by about ±15 ms.
- Not covered: rotaru2026 (standardised copy pruned; an earlier 3-subject cache gave +20.6 [+14, +24] LODO); MEG
  (no `trf` template).
