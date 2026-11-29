# bentum2023: marker drift kept, ~-65 ms DNN offset and per-block classifier onsets documented (2026-11-18/19, written up 2026-11-29)

**Sign convention.**
- DNN / classifier offsets and onsets (accou2023 match-mismatch classifier, `data_campaign/scripts/dnn_offsets.py`, `cnsp_datasets.align.scan`): negative = the bentum2023 EEG response comes later than accou2023's (the onset marker is early relative to the sound). This is the opposite sign to the TRF match offset d of `docs/VALIDATION.md`.
- Marker drift: positive = the EEG clock runs fast against the sound card (the adaptor resamples each block to the audio clock).
- The classifier grid's drift has the opposite sign to the marker drift (`joint_fit` convention), so "grid minus marker" below is `drift_ppm + marker_drift_ppm`.

**Summary.** Each block has software onset and end markers (no stimtrack). The end markers give a per-recording drift of **33.6 ppm** (median, IQR 28-37.5, 150 recordings; end residual MAD-SD 0.54 samples). The stimulus-PC logs show that the end marker follows the sound card, so the adaptor corrects this drift (default `drift_correction="recording"`).

Two brain-based estimates disagree with the markers' timing:
1. An accou2023 DNN puts the response **~65-71 ms later** than accou2023's in all three conditions (dialogue -68.8, news -65.4, story -70.9 ms; CIs ±2-3 ms; 38-42 subjects).
2. A per-block onset x drift grid with the same kind of classifier finds onsets of median -62/-63/-65 ms (block SD 24-36 ms) and 16-24 ppm more drift than the markers.

The extra drift is **not** supported by TRFs (45 subjects, two tests), so the marker drift stays. The constant offset is documented, not applied; it is most likely a playback latency of the setup, but there is no stimtrack to confirm it. Per-block classifier onsets improve 8-16 Hz TRF prediction (62-73% of subjects) but not 0.5-8 Hz; they are documented as a candidate, not applied. Grade **poor** (user, 2026-11-24).

## 1. Question
1. The markers are software events on a ~17 ms grid. Do the onset/end markers and the drift they imply give the timing of the sound, or does the EEG show extra drift (the DNN alignment of 40 dialogue blocks suggested ~13 ppm)?
2. Is there a constant or per-block onset error, and should the adaptor correct it?

## 2. Data
- Radboud RDR `dutch_eeg_speech_register_corpus_dsc_807_v1`: 48 participants, BrainVision 31 channels (26 scalp, 4 EOG, right mastoid; reference left mastoid), 1620 blocks in 150 recordings. The adaptor rebuilds the stimuli from the CGN and IFADV corpora (`notes.md`). The download is at `/data_storage/gu08wuvu/datasets/bentum2023/downloaded` (read-only, still present 2026-11-29).
- No standardised copy was used: all tests read records straight from the adaptor (commits of 2026-11-18/19). The run-2 standardisation (`tmp/review/bentum2023/run2/`) was still in progress when this report was written and has no validation yet.
- Reference: accou2023 (stimtrack-aligned) via its match-mismatch classifiers. Evidence:
  - `tmp/review/bentum2023/` (`notes.md`, `drift_sweep*`, `grid_align/`, `trf_compare/`, `join_delay/`);
  - `tmp/review/dnn_offsets/bentum2023_*.json`;
  - `tmp/review/timing.md`.

## 3. Method
The scripts are in `data_campaign/scripts/investigation/`:
- moved from `tmp/review/scripts/bentum_*.py` and `tmp/review/bentum2023/{grid_align,join_delay}/` and renamed `bentum2023_*.py`;
- machine paths are replaced by `paths.R`, and the download is expected at `paths.R.parents[1] / "bentum2023/downloaded"`;
- two scripts need the untracked `playground/` (env `CNSP_PLAYGROUND`).

1. Stimulus construction from the XML (file layout, gaps, nominal vs wav durations): `bentum2023_concat.py <XML_INFO> <cgn> <ifadv>`.
2. Marker reliability:
   - prepare -> onset delay and end-marker residual after the drift model: `bentum2023_triggers.py <download>`;
   - the drift model itself is the adaptor's `drift.py` (`estimate_drift`; analysis in `drift_analysis.ipynb`);
   - rounding of the XML file durations vs extra time per join: `bentum2023_join_delay.py <out>`.
3. Drift test with the validator's high-frequency tiers (30-60 Hz "mlr", 30-250 Hz "brainstem") on dialogue blocks, marker drift + delta: `bentum2023_drift_sweep.py <download> <out.json> 10 -10,0,13,26 <dir>` (10 subjects) and `... 45 0,13 <dir>` (all subjects).
4. Validation per condition with and without drift correction, 10 subjects, right-mastoid reference: `bentum2023_validate.py <download> <out> 10 <conditions> none,recording`.
5. Classifier onset x drift grid per block: `bentum2023_grid_align.py <out> --condition <c>` (GPU; bad/doubtful blocks excluded).
   - Lag scan ±500 ms in 5-s windows, joint fit over -150..150 ppm, jackknife SEs, three same-condition null stimuli.
   - Per recording, blocks that are not conclusive get the pooled drift.
6. Forward TRFs (leave-one-subject-out r, 0.5-8 / 8-16 / 16+ Hz) for the same blocks with marker drift, grid drift (onset at the marker) and grid drift + onset: `bentum2023_trf_compare.py <out>` (uses `playground/bentum2023/full_run.py`).
7. DNN offset per condition: `data_campaign/scripts/dnn_offsets.py` (accou2023 classifier, ~100 trials per condition).
8. Report figure from the saved tables: `python -I data_campaign/scripts/investigation/bentum2023_grid_plot.py <R>/bentum2023/investigation/grid_dnn.png`.

## 4. Results
### 4.1 Markers and drift
- Prepare -> onset marker delay: 500 ms + 1..20 ms, uniform (SD 5-6 ms per condition). The presentation software releases events on a ~17 ms grid. Onset and end markers agree to ~1 ms.
- Drift from the markers (exact block durations from the wavs), over 150 recordings:
  - median **33.6 ppm** (IQR 28.0-37.5, range 18-44);
  - constant end offset c = -1.18 samples;
  - end residual MAD-SD **0.54 samples** (0.80 with the XML's rounded durations);
  - uncorrected, this is ~30 ms over a 900-s dialogue.
- Stimulus-PC logs (1627 blocks): the logged duration exceeds the nominal by +5.0 / +11.5 / +21 ms for 257 / 717 / 900 s blocks (~15-20 ppm; the sound card runs slow against the PC). So the end marker is written when the sound card finishes, and the marker drift is EEG vs sound card, as needed.
- The XML file durations are rounded to whole ms. Summed over a news block, this gives a stimulus-specific end offset of up to 2.6 ms (r = 0.96 with the observed end discrepancy). With exact durations, ~0.1 ms per 900-ms join remains (95% CI ~0.05-0.19 ms, 1-2 audio samples); not corrected.

![Joins vs rounding](join_delay.png)
*End-marker discrepancy per news stimulus against its rounding error (A), against the number of joins (B, D), and the per-join estimate (C). Look at the identity line in A (the rounding explains the stimulus-to-stimulus spread) and the ~0.1 ms per join left with exact durations.*

### 4.2 Extra drift: not supported
- 10 subjects, dialogues, marker drift + {-10, 0, +13, +26} ppm:
  - 30-250 Hz is best at +13 (mean z 0.69 vs 0.02; SNR 1.11, p 0.03);
  - 30-60 Hz is best at +0 (SNR 1.07 vs 1.05) and worse at +13 / +26.
- All 45 subjects, +0 vs +13 ppm. The 10-subject hint does not replicate:
  - 30-250 Hz: SNR 1.004 (p 0.34) vs 1.011 (p 0.23); subjects split 22/23; half-splits pick the same stretch in 16%.
  - 30-60 Hz: SNR **1.061 (p 0.04, 6/45 subjects) at the marker drift** vs 1.039 (p 0.18, 0/45) at +13; half-splits agree at chance (49%).
- Grid: drift 16-24 ppm more negative than the markers in every task.
  - Median per conclusive block: dialogue -16.4, story -18.4, news -23.9 ppm; per recording -15.6 / -19.3 / -25.4.
  - **Uncorrelated** with the marker drift across recordings (r -0.04..0.06), although the marker drift varies by ~10 ppm between recordings.
  - Conclusive blocks: 46/239, 57/276, 19/801.
- TRFs (44-48 subjects): grid drift with the onset at the marker vs marker drift changes nothing in any task or band (delta r -0.0004..+0.0001; 40-56% of subjects better).

![Drift test, all subjects](drift_sweep_all.png)
*Per-subject high-frequency TRF z (vs own nulls) at the marker drift and +13 ppm (top), each subject's best stretch and split-half agreement (bottom), 45 subjects, dialogues. Look at the flat means, the 22/23 split and the scattered split-half cloud: the test cannot see a 13-ppm difference.*

### 4.3 Onset offset
- DNN, accou2023 classifier:

  | condition | offset | 95% CI | subjects | median | range |
  |---|---|---|---|---|---|
  | dialogue | **-68.8 ms** | -70.6..-66.9 | 42 | -69.7 | -158..-53 |
  | news | **-65.4 ms** | -68.3..-62.6 | 38 | -64.8 | one subject at +106 (cycle jump) |
  | story | **-70.9 ms** | -73.1..-68.9 | 39 | -71.1 | -93..-55 |

  Clean-speech datasets aligned by hardware sit within ±5 ms of accou2023 with the same classifier (`tmp/review/timing.md`).
- Grid onsets per block (blocks beating their nulls): median **-62 / -63 / -65 ms** (dialogue / story / news; 227/239, 272/276, 782/801 blocks), SD 36 / 33 / 24 ms.
- Validation, 10 subjects, 0.5-8 Hz:
  - r 0.031 (news), 0.038 (story), 0.020 (dialogue);
  - 9/10, 9/10, 7/10 subjects significant;
  - TRF peaks at 156 / 156 / 219-234 ms;
  - no condition passes 30-60 or 30-250 Hz (SNR 0.86-1.07), with or without drift correction.
- TRFs with grid drift + per-block onset:
  - peaks move ~62 ms earlier, as the onsets imply;
  - **8-16 Hz** prediction improves in every task (median delta r +0.0006..+0.0010; 62-73% of subjects better);
  - 0.5-8 Hz is unchanged (48-56%); 16+ Hz is mixed (dialogue better, story worse).

  A constant shift cannot change r inside the TRF lag window, so the gain comes from the per-block onsets (blocks better aligned to each other). That fits the ~17-ms software grid. Block-to-block latency and classifier noise are not separated.

![Classifier grid and DNN offsets](grid_dnn.png)
*A: marker drift per recording (grid subset). B: grid minus marker drift for the conclusive blocks, against the recording's marker drift. C: per-block grid onsets per condition. D: DNN offset per subject with the mean and 95% CI. Look at the cloud in B centred at -16..-24 ppm with no trend (the extra drift is not tied to the marker drift) and the same ~-63 ms onset in all conditions (C, D).*

![TRFs: markers vs grid](trf_compare.png)
*Forward TRF RMS over channels per condition (columns) and band (rows), with marker drift (blue), grid drift (grey) and grid drift + onset (orange); median LOSO r in the legend. Look at grey on top of blue (the drift makes no difference) and the orange 8-16 Hz peaks, ~60 ms earlier and higher.*

## 5. Alternatives considered
- **Grid / DNN drift (marker + ~13-24 ppm)**: rejected. There is no TRF support (two tests, 45 subjects), the grid excess is uncorrelated with the marker drift, and the stimulus-PC logs confirm that the markers measure EEG vs sound card.
- **No drift correction**: rejected. It leaves ~30 ms over a dialogue, and the drift evidence is hardware-like (markers + logs).
- **Shift all blocks by the DNN offset (~-65 ms)**: not applied. It is brain-based and the same for all conditions, and the dataset passes the low tier without it. Users who need absolute latency can shift the EEG ~65-70 ms earlier.
- **Per-block classifier onsets**: they help 8-16 Hz only, need a classifier run per block, and are estimated from the same data. Kept as a candidate for adaptor-applied offsets (`data_campaign/PLAN.md`, future work).
- **The 2026-11-18 reading "offset specific to the dialogues"** (0.5-8 Hz TRF peaks 65-80 ms later than news/story, 10 subjects): superseded by the DNN per condition. Those peaks lie on a 15.6-ms grid and were too coarse.

## 6. Decision
- Default: `drift_correction="recording"` (marker drift per recording, each block resampled to the audio clock).
  - `drift_correction=None` undoes it.
  - `marker_offset` overrides the fitted constant end offset.
  - No onset shift and no per-block onsets (there is no option for either).
  - Bad / doubtful blocks are included by default (`exclude_usability` skips them).
- The drift decision was taken by the coordinator on 2026-11-19 (recommendation in `tmp/review/bentum2023/notes.md`). The user accepted grade **poor** on 2026-11-24 (software markers on a ~17-ms grid; DNN offset -65..-71 ms documented, not applied).

## 7. Caveats
- Circularity: the grid and DNN estimates come from the same EEG they would correct, so the TRF comparison of grid onsets is optimistic.
- The cause of the ~-65 ms offset (sound-card / buffer latency vs response latency) cannot be verified: there is no stimtrack. A latency that is constant within a block but differs between blocks is invisible in the markers.
- All tests ran on records straight from the adaptor of 2026-11-18/19, before the 2026-11-25 restructure (wav scaling, TextGrid writer, renamed bad channels). None has been repeated on the run-2 copy, which was still being written on 2026-11-29, and no run-2 validation exists yet.
- The grid excluded bad / doubtful blocks (the adaptor default then); 140 of 150 recordings appear in it.
- The docstring of `bentum2023_grid_align.py` and the review notes name the `fs128_1020-64_broadband` classifier, but the runs used the script's default model (`fs512_1020-64_broadband`; there is no `--model` in `queue.sh` / `resume.sh`). Which classifier produced `grid_align.csv` is therefore uncertain (both are accou2023 classifiers).
- `bentum2023_trf_compare.py` and `bentum2023_grid_align.py` depend on `playground/` (untracked: `full_run.py`, the classifier weights). Their numbers cannot be reproduced from the repository alone.
- `notes.md` quotes the DNN subject range as -83..-53 ms; two subjects lie outside it (-158 dialogue, +106 news: cycle jumps).
- The dataset has no user-facing `README.md` yet.
