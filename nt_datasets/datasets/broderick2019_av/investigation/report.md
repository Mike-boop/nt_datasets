# broderick2019_av: are the A / V / AV condition labels correct? (2026-11-29)

Answer: **yes**. The labels are correct for all 21 subjects. Runs 1-15 are audio-only (A), runs 16-30 are visual-only (V) and runs 31-45 are audiovisual (AV). Run k of each condition is the video `Stimuli/Run<k>.mat` (`stim_run = run % 15 or 15` in the adaptor). No subject has two conditions swapped. The data can't confirm or rule out a single mislabelled run (see Caveats).

Sign convention: no latencies or offsets are estimated here. Nothing is corrected.

## 1. Question
The Dryad "Speech in Noise" folder codes the condition only in the file names: `subN_a_1..15`, `subN_v_16..30` and `subN_av_31..45`. The adaptor maps them to `sin` (A), `V-natural` (V) and `AV-sin` (AV). We asked whether these labels are right. A swapped A/V block would put silent-video EEG under an audio label.

The package ships no audio and no envelopes. The run-2 validation therefore produced no scores ("no speech audio or envelope stimulus" for all 945 trials, tier `none`). The only stimulus feature is the timing of the content words in each video: `wordVec`, `onset_time` and `offset_time` in `Stimuli/Run1-15.mat`, with 84-110 words per 60-s run. These are only the content words that `stim.m` kept from the word2vec vocabulary.

What the documentation says:
- The folder's readmes are `EEG/Readme.txt`, `Stimuli/Readme.txt` and `Behavioural Data/Readme.txt`. The shared download kept them after pruning. The Dryad record's usage notes list only the zip files. **None of them describes the a/v/av split or the run numbering.** The only description is the file names.
  - `Behavioural Data/Readme.txt`: "Intelligibility ratings for Audiovisual and Audio-only speech in noise. Format: Subjects x Run x Condition (1=Audiovisual, 2=Audio)".
- The paper is Broderick et al. 2018, Curr Biol (`papers/broderick2018.pdf`). Its data were first published in Crosse, Di Liberto & Lalor 2016, J Neurosci. The paper says: 21 subjects; fifteen 60-s videos of one male speaker, exported as A, V and AV; the soundtracks were mixed with spectrally matched stationary noise (the text reads "9 dB"); "the presentation order of A, and AV repetitions was randomized across the 15 videos and across subjects". So within a condition the run number indexes the video, not the order of presentation.

## 2. Data
- Run-2 standardised copy `tmp/review/broderick2019_av/run2/standardised` (adaptor commit 1ffd6e7): 21 subjects × 45 runs of 60 s, 128 EEG channels at 128 Hz, no channels marked bad. Each subject has all 45 files (counts check: 945).
- The raw shared download (`broderick2019_natural/run2/download`) was pruned and keeps EEG for sub1/10/11 only. Only its readmes, `stim.m` and the ratings file were read.
- No reference dataset is used. The tests compare conditions and subjects within the dataset.

## 3. Method
Scripts are in `data_campaign/scripts/investigation/`. `W` = `tmp/review/broderick2019_av/investigation`.

```
python -I broderick2019_av_labels.py cache <standardised> W    # per subject: 1-8 Hz @64 Hz (60 s), 0-20 Hz @128 Hz (first 1.5 s), avg ref
python -I broderick2019_av_labels.py trf W                     # word-onset TRFs
python -I broderick2019_av_labels.py onset W                   # trial-onset responses
python -I broderick2019_av_labels.py isc W                     # inter-subject similarity, all condition x video pairs
python -I broderick2019_av_labels_plot.py W W/figs             # figures + W/summary.json
```

1. **Inter-subject similarity (main test).** One subject's run of video i in condition c is compared with the leave-one-out mean EEG of the other 20 subjects in condition c′ and video j. Measure: Pearson r per channel, at 1-8 Hz, with the first 2 s dropped. The score is the same-video r (i = j) minus the mean of the 14 other videos; as a z per run, it is measured against the 28 mismatched pairs in that row and column. A shared response between conditions c and c′ can only come from a shared modality: A-A and AV-AV share sound, V-V and AV-AV share the visual input. So each run has an *auditory signature* (similarity with the others' A runs) and a *visual signature* (with their V runs). A runs should show only the auditory one, V runs only the visual one, and AV runs both. The scalp topographies of the signatures tell auditory from visual cortex, which anchors which condition is which without relying on the labels themselves.
2. **Video mapping.** The same similarity is computed for all 15 × 15 video pairs and all condition pairs. The diagonal must win if run k is video k in every condition and for every subject.
3. **Word-onset TRF.** Content-word onset impulses, lags −0.2..0.8 s, ridge regression on z-scored lagged regressors. For each subject and condition, the TRF is trained on 14 runs and tested on the left-out run (leave-one-run-out cross-validated r per channel). Null: the same model scored with the other 14 videos' word timings (mismatched text); the subject-level p95 is a bootstrap of one mismatch per run. Clusters by electrode position: fronto-central (FC, 13 channels) and occipital (OCC, 12 channels).
4. **Trial-onset response.** The EEG starts at the speech onset. The first 1.5 s (0-20 Hz, first 16 ms as baseline) was averaged per condition, and each run was classified against leave-one-subject-out templates.
5. **Behaviour.** The intelligibility ratings, AV vs A.

## 4. Results
**Inter-subject similarity** (`signatures.png`, `isc_topo.png`). Group-mean same-video gain, r × 1000. Rows are the subject's labelled condition; columns are the other subjects' labelled condition.

| | others A | others V | others AV |
|---|---|---|---|
| subject A | **16.7** | −0.4 | 10.7 |
| subject V | −0.4 | **33.4** | 29.2 |
| subject AV | 11.2 | 29.4 | **38.4** |

- **A and V share nothing**: −0.4 in both directions; only 12 of 21 subjects have a same-video gain above 0 for A-V, which is chance. AV shares with both A and V: exactly the pattern of the labelled design.
- The topographies separate the two modalities: A-A is central and temporal (FC gain 0.032, OCC 0.016); V-V (FC 0.031, OCC 0.052) and V-AV (OCC 0.047) are occipital. The condition labelled V is the one that drives visual cortex; the condition labelled A drives no visual cortex and shares nothing with V.
- Per subject (mean z over 15 runs; the 95% limit for the mean is 0.51):

  | runs | visual signature significant | auditory signature significant |
  |---|---|---|
  | A-labelled | 1 / 21 (sub-001, 0.75) | 17 / 21 |
  | V-labelled | **21 / 21** | 0 / 21 |
  | AV-labelled | 21 / 21 | 12 / 21 |

  Within subject: visual(V) > visual(A) in 21/21 (smallest difference +0.94; Wilcoxon p = 6e-5); visual(AV) > visual(A) in 21/21 (+0.68; p = 1e-6); auditory(A) > auditory(V) in 20/21 (p = 9e-5); auditory(AV) > auditory(V) in 20/21 (p = 8e-5). A swap of two condition blocks in any subject would reverse at least one of these comparisons for that subject; none is reversed beyond noise (the two 20/21 exceptions differ by −0.05 and −0.08).
- Per run, the signatures are weaker but still separate the conditions: AUC of the visual signature 0.87 for V vs A runs and 0.85 for AV vs A; AUC of the auditory signature 0.72 for A vs V. No A run has a visual z > 3. Two V runs have an auditory z > 3 (sub-011 run 26, sub-021 run 22); about 0.4 such runs are expected by chance out of 315, and both have a normal visual signature.

**Video mapping** (`mapping.png`). The same video beats the mean of the other videos for every subject in A-A, V-V, AV-AV and V-AV, and for 20/21 subjects in A-AV.

| condition pair | same-video r | other-video r | runs where the same video ranks 1 of 15 | chance |
|---|---|---|---|---|
| V-V | 0.038 | 0.0045 | 167 / 315 | 21 |
| AV-AV | 0.044 | 0.0057 | 180 / 315 | 21 |
| V-AV | 0.034 | 0.005 | 136 / 315 | 21 |
| A-A | 0.022 | 0.005 | 70 / 315 | 21 |

So video k is the same video in all three conditions; the adaptor's `Run{run % 15 or 15}` is right, and no subject has a shuffled block.

**Word-onset TRFs** (`trf.png`, `trf_subjects.png`). Median CV r, with the number of subjects above their mismatched-text p95 in brackets.

| cluster | A | V | AV |
|---|---|---|---|
| FC | 0.013 (11/21) | 0.013 (12/21) | **0.028 (19/21)** |
| OCC | 0.008 (4/21) | **0.025 (16/21)** | **0.027 (17/21)** |

- V and AV have an occipital positivity at 0-300 ms (visual). A has no occipital response and a weak central/temporal one: with the paper's noise level, and only content-word onsets as regressor, the auditory word TRF in A is small. AV > A, as expected in noise.
- The run's own text ranks first of the 15 texts in 51 (A), 75 (V) and 120 (AV) of 315 runs, against 21 by chance: the word timings belong to the runs in every condition.

**Trial-onset response** (`onset.png`). Uninformative for this question: all three conditions show the same fronto-central onset response (a P2-like peak at about 200 ms, similar amplitude, including V), and per-run classification against condition templates is at chance (310 of 945 correct). So the V trials also start with a non-visual or supramodal onset event: either the noise was played in V too, or it is the vertex potential to any onset; neither can be checked from the shipped files. The trace SE of AV is wide because of one artefact in sub-013's AV runs.

**Behaviour.** Intelligibility ratings: mean 6.4 for AV and 2.8 for A, with AV > A in 22/22 rated subjects, consistent with A being speech in noise and AV adding the face. The file has **22** subjects; the EEG has 21.

Figures:
- `signatures.png`: auditory vs visual signature per subject (left) and per run (middle), and the 3 × 3 condition matrix (right). Look for three separate clusters: A at the bottom right, V at the top left, AV at the top right.
- `isc_topo.png`: per-channel same-video gain for six condition pairs. A-A is central/temporal, V-V and V-AV are occipital, and A vs others' V is blank.
- `mapping.png`: 15 × 15 video-by-video similarity per condition pair, and the per-subject diagonal advantage. A bright diagonal means run k is video k.
- `trf.png`: grand-mean word-onset TRFs (FC and OCC clusters), the CV r gain maps and the TRF weight maps at 100-250 ms. V and AV are occipital; A is weak and not occipital.
- `trf_subjects.png`: per-subject CV r with the mismatched-text p95 (ticks), for the FC and OCC clusters.
- `onset.png`: trial-onset responses; identical across conditions, which is why this test is uninformative.

## 5. Alternatives considered
- **Envelope / acoustic TRF or the validator's tiers.** Impossible: no audio or envelope is shipped, and the soundtracks are not in the package.
- **Trial-onset ERP as a modality marker.** Tried (test 4); the response is identical across conditions, so it cannot tell A from V.
- **Single-run relabelling.** Not attempted: with 60-s runs the per-run signatures overlap (AUC 0.72-0.87), and a per-run decision would mislabel more runs than it fixes.

## 6. Decision
No change to the labels: the adaptor's `a` → `sin`, `v` → `V-natural`, `av` → `AV-sin` and the video mapping are correct. The alignment grade is unchanged: there is no stimulus waveform, so these tests say nothing about onset timing. Metadata fixed alongside (2026-11-29): `dataset.json` participants 45 → **21** (45 is the run count; `listening_hours` 15.75 = 21 × 45 min is right), and notes.md says that the trial numbers index the video within each condition, not the (randomised, unshipped) presentation order.

## 7. Caveats
- **Circularity.** The signatures use the other subjects' labels as templates, so a swap applied identically to all 21 subjects would be invisible to them. The modality-specific topographies close that gap: the V-labelled similarity is occipital, and the A-labelled condition is the only one with no visual-cortex share.
- **Single runs.** A single mislabelled run inside a block cannot be excluded at 60 s per run. Mislabelled runs would have to be rare: no A run shows a visual z > 3. sub-001's A runs have a slightly raised visual signature (0.75, the only A-labelled subject above 0.51); their auditory signature is also present. The two V runs with auditory z > 3 (sub-011 run 26, sub-021 run 22) are at the chance level.
- **Content of the V trials.** Whether the V trials were silent or carried the stationary noise is not documented. The adaptor's name `V-natural` suggests no noise; the identical onset response leaves the question open. It doesn't affect the labels.
- **The A condition is weak.** The auditory tracking in A is weak (A-A gain is half of V-V), which fits the low intelligibility (rating 2.8/10): a property of the stimuli, not a sign of mislabelling.
