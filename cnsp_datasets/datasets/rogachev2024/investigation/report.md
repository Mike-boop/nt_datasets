# rogachev2024: onsets at the software story-start markers, checked by the per-trial lag sweep (2026-11-24, written up 2026-11-29)

**Sign convention.** Per-trial lag-sweep offset (validator, 0.5-8 Hz forward model) > 0: the response comes later than
the shipped timing implies, i.e. the shipped onset is early (`docs/VALIDATION.md`, offset). The same for the
template offsets against accou2023 and schueller2024.

**Summary.** The release (OSF c3agw, CND, 52 children aged 3-8, 1-15 Hz EEG at 500 Hz) ships the authors' trials cut
from a software story-start marker (Presentation; markers not shipped) to the story length: EEG sample 0 = wav
sample 0. Nothing can be checked against hardware, so the timing decision rests on the EEG. The adaptor keeps the
shipped timing (no correction). Evidence: the shipped envelope sits at lag 0 against the wav (all four stories); the
low-tier TRF rises from ~25 ms and peaks at 125 ms with nothing at negative lags; per-trial lag-sweep offsets in
children with significant tracking have median **+2 ms** (IQR -16..+19 ms; per story +9 / +2 / -3 ms), 85% within
+-50 ms; run 2 repeats the low tier (r 0.038, 42/52). The template offset against accou2023 (+58 ms, CI 39-87;
median child +30 ms) is not used as a timing error: it is 0.5-8 Hz (cycle-ambiguous), not indicative, and children
respond later than adults. The seven wombat-story children track weakly in every story, read as a property of these
younger children, not an onset error. Grade medium.

## 1. Question
The trials are cut by the authors at a story-start marker of unknown type, with no end marker and no audio channel.
Is EEG sample 0 the sound onset? Is any story (in particular the wombat story, heard by seven children who track
weakly) offset?

## 2. Data
- OSF c3agw: `dataCND/dataParticipant_NP*.mat` (31 ch, 500 Hz, 1-15 Hz, average reference), `dataStim_*.mat` (authors'
  envelope, word onsets, semantic dissimilarity), four story wavs. 52 children, 148 trials, 10.9 h. Download verified
  against OSF md5 (2026-11-24).
- Standardised 2026-11-24 (validated) and the run-2 copy `tmp/review/rogachev2024/run2/standardised` with
  `run2/validation/` (148 trials, 10.9 h).

## 3. Method
Scripts in `data_campaign/scripts/investigation/rogachev2024_*.py` (moved from `tmp/review/scripts/rogachev2024/`,
paths replaced by `paths.R`); they read the download in `tmp/review/rogachev2024/download` (deleted with tmp).
1. Mapping and lengths: `python -I rogachev2024_explore.py` (trial and feature lengths, `stimIdxs`, story by length),
   `python -I rogachev2024_check_env.py` (shipped envelope vs the wav's Hilbert envelope, lag), `python -I
   rogachev2024_check_chans.py` (channel order vs standard_1020, correlation vs distance).
2. Validation: `python -m cnsp_datasets.validate rogachev2024 --tiers low --reference average` (2026-11-24); run 2 with
   all tiers and the template offsets.
3. Per-trial lag sweep from the validation (offset of the 0.5-8 Hz forward model, +-0.5 s), summarised per story and
   per child: `python -I rogachev2024_offsets.py`.

## 4. Results
### 4.1 Features and lengths fix the mapping and sample 0
- Every EEG trial and every stim feature is exactly round(wav duration x 500) samples; story index 3 (GD or WB) is
  told apart by length. The shipped envelope correlates 0.88 with our Hilbert envelope of the wav **at lag 0** in all
  four stories, so the authors' features start at wav sample 0.

### 4.2 Lag sweep centred on 0
- Significant children: median offset +9 ms (HG), +2 ms (BW), -3 ms (GD); overall **+2 ms**, IQR -16..+19 ms, 85%
  within +-50 ms. Large offsets only in children without significant tracking; 4 trials without an estimate, 4 at the
  +-0.5 s edge.
- Wombat children (7): weak tracking in every story (r ~0.01 in HG and BW too; 2/7 significant; their WB offsets
  +454 and -33 ms). The authors' own env_corr is equally low for them (Mann-Whitney p 0.0005 vs the others) and they
  are younger (median 54 vs 69 months; r rises with age, Spearman 0.37, p 0.006). Their HG/BW offsets scatter both
  ways rather than sharing a shift.

![Per-trial offsets](offsets_per_subject.png)
*Per-trial lag-sweep offset per child and story (filled: child significant, p_circ < 0.05): look at the filled points
clustered within a few tens of ms of 0 in every story, and the large offsets only among non-significant children
(open), including the wombat children (NP1022xx, NP1122xx).*

### 4.3 Validation, run 2
- Low tier: mean r 0.038 (median 0.043), **42/52** children above the circular-shift null, TRF GFP peak 125 ms
  (rises from ~25 ms, second peak ~290 ms), nothing at negative lags; per-child r reproduces the authors' env_corr
  (Spearman 0.93, 2026-11-24). Higher tiers not applicable (15 Hz low-pass).
- Template offsets (validator, 0.5-8 Hz, not indicative): accou2023 +57.8 ms [39.2, 87.1] (48 children; median child
  +30 ms); schueller2024 (MEG, other modality) -2.4 ms [-14.2, 9.0]. Within-trial drift +56 ppm [-62, +130] (n 38):
  noise at this resolution.

![Run-2 validation](validation_run2.png)
*Run-2 validator: per-child r against the null, the 0.5-8 Hz grand TRF, and the (not applicable) high tiers and
coherence: look at the TRF starting after 0 and peaking at ~100-125 ms, and the header's template offsets that
disagree in sign between references (accou2023 +58, schueller2024 -2 ms), i.e. no consistent onset error.*

## 5. Alternatives considered
- **Correct by the accou2023 template offset (+58 ms)**: rejected; the 0.5-8 Hz match is cycle-ambiguous and marked
  not indicative, the other reference gives -2 ms, the per-trial lag sweep is centred on +2 ms, and children's
  cortical responses are expected later than adults'.
- **A WB-specific onset correction**: rejected; the wombat children are weak in all stories, with no shared shift.
- **Dropping the wombat children**: not needed; they are kept and their weak tracking is documented.

## 6. Decision
- Default: shipped timing (`alignment_method` `onset_only`, EEG sample 0 = wav sample 0), no onset or drift
  correction, native 500 Hz. No option is needed (nothing is changed).
- Validation tier low; grade **medium** (software marker, shipped epochs, validated by the low tier with a plausible
  TRF and per-trial offsets centred on 0), recorded in notes §8 (2026-11-24).

## 7. Caveats
- The marker type (parallel port vs TriggerBox) and any marker-to-sound latency are undocumented; the EEG check is at
  the 0.5-8 Hz resolution of the lag sweep (tens of ms), and the absolute latency of children's responses is not a
  calibrated reference.
- Drift is not measurable (no end marker; trials cut to the stimulus length); 20-50 ppm would be 7-17 ms at the end
  of the longest story.
- No 1-15 Hz template match was run: no hardware-aligned child dataset exists as a reference, and an adult template
  would confound timing with developmental latency.
- Upstream: seven wombat children shipped where the paper says six; no licence.
