# broderick2019_cocktail: corrected attention labels, and the ~45 ms late attended response (2026-11-18/19, written up 2026-11-29)

**Sign convention.**
- DNN offsets (accou2023 match-mismatch classifier, `data_campaign/scripts/dnn_offsets.py`): negative = the cocktail-party response comes later than accou2023's.
- TRF peak latencies are lags of the 0.5-8 Hz forward-model GFP (positive = after the stimulus).
- In `docs/VALIDATION.md`'s convention (d > 0 = later), the DNN -45 ms corresponds to d ≈ +45 ms.

**Summary.** The timing is the shipped CND timing: the EEG is "time-locked to the onset of the speech", at 128 Hz, with no triggers, from the same pipeline as broderick2019_natural.

What departs from the download is the **attention mapping**. The EEG Readme's rule (subjects 1-17 attend "20000 Leagues") is wrong for 16 of 33 subjects. The adaptor hard-codes the dataset's correction note, and the EEG confirms it: the attended story out-encodes the ignored one in 27/33 subjects, vs 21/33 with the Readme rule.

The DNN finds the attended response **45 ms later** than accou2023's (CI 40-57), while natural speech from the same lab and pipeline is +4.8 ms. A new check from the saved validations puts the TRF peaks at:
- 188 ms for the attended story;
- 172 ms for the ignored story (same EEG);
- 156 ms for natural speech.

An onset error would delay both streams equally. Attended minus ignored is +16 ms per subject, but not significant (p 0.46, on a 15.6-ms grid). The offset is documented, not applied; whether it is an attention latency or a timing error is unresolved. Grade **poor**.

## 1. Question
1. Which story did each subject attend? The Readme and the correction note disagree.
2. Is the ~45 ms late response (DNN) a timing error of the shipped data, or a response-latency effect of attending in a two-talker scene?

## 2. Data
- Dryad doi:10.5061/dryad.070jc (Broderick et al. 2019), Cocktail Party: 33 subjects x up to 30 runs of ~60 s. BioSemi 128 ch + mastoids at 128 Hz; two stories (20000 Leagues in the left ear, Journey in the right ear); envelopes and word timings; the correction note `Cocktail_Party_Read_Me_-_Correction.rtf`.
- Standardised copy of 2026-11-18 (adaptor commit 2d21508, corrected labels) and its validations in `tmp/review/broderick2019/broderick2019_cocktail/` (`validation.json`, `validation_unattended.json`).
- Natural speech: `tmp/review/broderick2019/broderick2019_natural/validation.json`. Coherence: `tmp/review/broderick2019/coherence/`. DNN offsets: `tmp/review/dnn_offsets/broderick2019_{cocktail,natural}.json`.
- The standardised copies are deleted. The run-2 fetch failed on 2026-11-29 with a permission error on the user secrets file (`tmp/review/broderick2019_cocktail/run2/fetch_failed_2026-11-29.log`).

## 3. Method
The scripts are in `data_campaign/scripts/investigation/`: moved from `tmp/review/scripts/{cocktail_ignored,plot_cocktail}.py`, with paths via `paths` and `FlatSourceV1` from `legacy_flat`.
1. Validator (0.5-8 Hz forward model, average reference) on the attended story, and on the ignored story with the same trials: `broderick2019_cocktail_ignored.py <standardised> <out>`. Attended vs ignored per subject (encoding r and 1-8 Hz coherence), figure: `broderick2019_cocktail_plot.py <R>/broderick2019 <out.png>`.
2. DNN offset (100 trials): `data_campaign/scripts/dnn_offsets.py`.
3. New (2026-11-29), from the saved validation jsons: `python -I data_campaign/scripts/investigation/broderick2019_cocktail_latency.py <out.png>`.
   - TRF peak latency per subject (GFP minus the null median, peak in 50-350 ms) for attended, ignored and natural;
   - paired attended - ignored (Wilcoxon);
   - DNN offsets per subject.

## 4. Results
### 4.1 Attention labels
- Corrected labels:

  | attended story | ear | subjects |
  |---|---|---|
  | 20000 Leagues | left (`competing-fL`) | 3 6 7 8 9 10 13 15 17 18 19 21 24 25 27 31 32 |
  | Journey | right (`competing-fR`) | 1 2 4 5 11 12 14 16 20 22 23 26 28 29 30 33 |

  Sixteen subjects are relabelled.
- The EEG supports the correction:
  - attended encoding r > ignored in **27/33** subjects with the correction, vs 21/33 with the Readme rule;
  - 11 of the 16 relabelled subjects favour the correction;
  - 1-8 Hz coherence is higher for the attended story in 24/33 subjects.
- Validation: attended median r 0.034 (28/33 subjects significant), ignored 0.015 (19/33). The attended TRF is ~1.4x larger.

![Attended vs ignored](cocktail_attended_vs_ignored.png)
*0.5-8 Hz TRF GFP over the null (top left), encoding r (top right), coherence spectra (bottom left) and 1-8 Hz coherence per subject (bottom right), attended vs ignored with the corrected labels. Look at most subjects above the diagonal and the larger, later attended TRF.*

### 4.2 Latency
- DNN offsets:
  - cocktail attended: **-45.2 ms** (CI -57.2..-39.9, 33 subjects, most at -70..-23; outliers at -298, -149, -115, +23, +107);
  - natural: **+4.8 ms** (+2.6..+7.0, 19 subjects).
- TRF peaks (64 Hz, per subject):

  | stream | median peak | IQR | grand GFP peak (validator summaries) |
  |---|---|---|---|
  | attended | **188 ms** | 125-203 | 203 ms |
  | ignored | **172 ms** | 109-203 | 172 ms |
  | natural | **156 ms** | 125-172 | 172 ms |

- Paired attended - ignored: median **+15.6 ms**; later in 18 subjects, earlier in 14, equal in 1; Wilcoxon p 0.46.
- The ignored stream shares the EEG and the onset with the attended one, so a timing error would show in both. The ignored TRF sits between natural and attended, but it is weaker and noisier. With a 64-Hz grid (15.6 ms) and an effect on a 50-ms scale, the test is underpowered.

![Latency](latency.png)
*A: mean max-normalised GFP for attended, ignored and natural. B: per-subject peak, attended vs ignored. C: DNN offset per subject with mean and CI, cocktail vs natural. Look at the later attended peak, the wide scatter in B, and the ~50-ms gap between cocktail and natural in C.*

## 5. Alternatives considered
- **Readme labels**: rejected. The dataset's own correction note and the EEG (27/33 vs 21/33) both contradict them.
- **Shift the EEG by the DNN offset (~45 ms)**: not applied, because a real latency effect cannot be excluded:
  - natural speech from the same pipeline is on time;
  - the other competing-speaker datasets differ (etard2019 -8 / +1 ms, jehn2025 -6 / -9 ms);
  - the attended response in two-talker scenes is known to have enhanced late components.

## 6. Decision
- Default: the shipped CND timing (EEG from stimulus onset, as shipped), with the corrected attention labels hard-coded (`ATTENDED_20000` / `ATTENDED_JOURNEY`; condition = attended ear). There is no onset option. Data standardised before commit 2d21508 carries the Readme labels.
- Who decided:
  - the labels: the coordinator, 2026-11-18;
  - the DNN offset is documented, not applied: this was pending as a user decision in `tmp/review/HANDOVER.md`;
  - grade **poor**: accepted by the user on 2026-11-24. `alignment_quality.md` notes it would be medium if the offset is a latency effect.

## 7. Caveats
- The timing cannot be verified independently: there are no triggers and no audio channel in the EEG files, and the CND "time-locked" claim is the authors'. The DNN and TRF latencies are brain-based and absorb any difference in response latency.
- The new latency check reuses validations from 2026-11-18, before the 2026-11-25 restructure (which routes the EEG through `broderick2019_natural/cnd.read_eeg`). No standardised copy exists now (the run-2 fetch failed), so the most direct test, a DNN offset on the ignored stream, was not run.
- The coherence script of the 2026-11-19 run (`coherence_timing.py`, in an old scratchpad) is lost; the coherence numbers come from its saved outputs.
- The dataset has no user-facing `README.md` yet.
