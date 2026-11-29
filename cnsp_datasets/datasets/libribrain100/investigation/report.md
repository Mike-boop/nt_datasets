# libribrain100: wav-to-event maps, the frame-rate fix and per-segment alignment (2026-11-21/22, written up 2026-11-29)

**Sign convention.** Wav maps: wav_time = k x timechapter + c (k = 1: the release's wav is on the events' time axis).
Per-segment lag = wav start - events' segment start (s); < 0: the release's wav reaches the segment earlier than the
events (its pauses are shorter than those played). TRF lags > 0: the response follows the regressor.

**Summary.** LibriBrain played each Sherlock chapter segment by segment (one software trigger per segment, 6-24 ms gaps),
and the MEG timing comes from the authors' events (`timemeg`). The release's chapter wavs are not the stimulus as
heard, so the adaptor rebuilds it per session by placing each segment's audio at its `timemeg`. Where in the wav each
segment starts is found by content: (1) **wavmap** (91 sessions): k = 1 within 20 ppm, c = 0-20 ms. A first version
of the envelope used a 220-sample hop for 22.05 kHz wavs (220.5 needed), read the frame rate as 100 Hz instead of
100.227 Hz and rescaled the wavs by 0.227%, so the rebuilt audio drifted ~1.4 s per 10 min against the annotations;
the annotation TRF test found it, and the fixed maps give the same word/phoneme kernel in every window. (2)
**segalign** (13 sessions: Sherlock3 ses-1-8, Sherlock4 ses-2/9, Sherlock6 ses-3/10/14): the wav is the right recording
but its pauses differ from those played, drifting to -9..-30 s by the session end, non-linearly; a per-segment lag
(1-ms refinement within +-150 ms, median local r 0.76-0.79, 100% of segments) puts every segment at its trigger. The
annotation TRF test passes on these sessions too. No MEG test has been run on the segalign sessions. Grade medium.

## 1. Question
1. The events place every word on the MEG clock, but the audio is a separate chapter wav: which wav did each session
   play, and where in it does each segment start?
2. After the first adaptor version, the rebuilt audio of 22.05 kHz wavs drifted against the annotations: why?
3. In Sherlock3 (all sessions) and four other sessions no single linear map holds: are the wavs wrong, or different
   edits of the same recording?

## 2. Data
- LibriBrain (Hugging Face pnpl): sub-0 raw FIF (Sherlock1-9, TIMIT, MOCHA-TIMIT, TheMoth) and the LibriBrain2 h5
  (sub-1-32, Sherlock1 ch 11-12); `derivatives/events` per session; chapter wavs (22.05 kHz; Sherlock9 44.1 kHz).
  TheMoth audio from OpenNeuro ds003020.
- Tables in the repository: `alignment/wavmap.csv` (91 sessions), `alignment/segmap.csv` (13 sessions, 13,882
  segments). Results and figures of 2026-11-21/22 in `tmp/review/libribrain100/`. A run-2 download exists
  (`tmp/review/libribrain100/run2/download`); no run-2 standardised copy or validation yet.

## 3. Method
1. Wav map: `python -m cnsp_datasets.datasets.libribrain100.alignment.wavmap <download>`: 100 Hz log-energy envelope
   of each candidate wav on the `timechapter` axis vs the events' word mask (first 300 s, +-30 s), then 60 s windows
   every 30 s, Theil-Sen line (k, c) and the range where the match holds.
2. Per-segment map: `python -m cnsp_datasets.datasets.libribrain100.alignment.segalign <download>`: lag curve in 30 s
   windows every 10 s (search near the previous lag), then per segment the lag refined within +-150 ms in a 10 s
   window, outliers (> 150 ms from a 5-segment running median) replaced.
3. Annotation TRF test (independent of the maps' criterion): ridge TRF from the authors' phoneme- and word-onset
   impulse trains (TextGrid, trial time) to the rebuilt audio's Hilbert envelope (< 50 Hz, 200 Hz) in 120 s windows;
   correct timing gives the same kernel in every window: `python -I
   data_campaign/scripts/investigation/libribrain100_annot_trf.py libribrain100 <download> <png>
   <condition:subject:session> ...`.
4. MEG checks: word-onset evoked field on sub-0 Sherlock1 ses-1 (`libribrain100_word_erf.py`); validation of
   subsets (`libribrain100_validate_subset.py`, `libribrain100_validate_sss.py`). TheMoth: word onsets vs ds003020
   TextGrids (`libribrain100_moth_match.py`).
5. Figure of the per-segment lags from the repository table: `python -I libribrain100_segmap_plot.py <png>`.

## 4. Results
### 4.1 Linear maps and the frame-rate bug
- 91 sessions map linearly: k = 1 (within 20 ppm), c = 0-20 ms (median 10 ms; 10 ms resolution). 87 hold over the
  whole session; Sherlock4 ses-2 and ses-9, Sherlock6 ses-3 and ses-10 break at 930-2040 s (handled by segalign).
- Bug (2026-11-21): integer hop fs // 100 = 220 samples for 22.05 kHz wavs made the envelope 100.227 Hz read as
  100 Hz; the wavs looked 0.227% too long (a spurious k = 44100/44000) and were rescaled, so the rebuilt audio drifted
  ~1.4 s per 10 min. The rebuilt audio against its own word mask did not catch it (the zero gaps line up with pauses
  by construction); the annotation TRF test did. Frames now use exact edges; Sherlock9 (44.1 kHz) was never affected.
- Segment playback: MEG interval between segment starts vs `timechapter` interval: slopes -400..+400 ppm plus a
  constant 12-16 ms gap (1-3 ms in Sherlock9), i.e. segments played back to back on the chapter clock.

![Annotation TRF with the bug](annot_trf_linear.png)
*Phoneme (left) and word (right) onset TRFs to the rebuilt envelope in 120 s windows, maps with the 0.227% rescaling:
look at the 22.05 kHz sessions (Sherlock1, 2, 4, 5, 7) where the kernel drifts and vanishes window by window,
while Sherlock9 (44.1 kHz), MOCHA-TIMIT and TheMoth are consistent.*

![Annotation TRF after the fix](annot_trf_fixed.png)
*The same after the frame-rate fix: look at every window's word kernel (dip at 0, peak 85-125 ms) and phoneme kernel
(peak 0-15 ms) overlapping in every session, including the h5 subjects 1 and 13.*

### 4.2 Per-segment alignment
- The 13 sessions' wavs are the right recordings (window r 0.6-0.8 throughout) but drift against the events,
  unevenly: final lags Sherlock3 -15.7..-26.5 s, Sherlock4 ses-2 -17.5 s (after a flat first ~16 min) and ses-9
  -11.0 s, Sherlock6 ses-3 -15.4, ses-10 -9.0, ses-14 -30.5 s.
- segmap: 100% of segments aligned in all 13 sessions, median local r 0.76-0.79; one outlier replaced (Sherlock3
  ses-8). Left out: Sherlock4 ses-8 (its wav matches 16% of the segments at r 0.25) and Sherlock3 ses-10-12 (no
  wav): no audio, MEG + TextGrid only. Sherlock3 ses-9 maps linearly.

![Per-segment lags](segmap_lags.png)
*Per-segment wav lag through each session from `segmap.csv`: look at the staircase-like, uneven drift to tens of
seconds (edited pauses), which no single line fits, and the flat start of Sherlock4/6 sessions until the break.*

![Annotation TRF on segalign sessions](annot_trf_segalign.png)
*Annotation TRF test on Sherlock3 ses-1 (55 min) and Sherlock4 ses-2 (whole session, including the 28 min after the
break), rebuilt with segmap: look at the overlapping kernels in every window, as for the linearly mapped sessions.*

### 4.3 MEG and other checks
- Word-onset evoked field (sub-0 Sherlock1 ses-1, 2836 words, gradiometers 1-20 Hz): GFP peaks at 195 ms (~2x the
  random-onset maximum): `timemeg` is on the MEG clock.
- Validation (2026-11-21/22): h5 sub-1-32 low r 0.054, 31/32 significant; sub-0 raw (Sherlock1, 2, 4 ses-2, 5, 7,
  TheMoth, MOCHA) low r 0.021; the raw 30-60 Hz TRF shows the stimulus artefact at 0 ms (timing to ~1 ms where the
  linear map holds). Tier low.
- TheMoth: LibriBrain word onsets vs ds003020 TextGrids: median offset -25..+8 ms per story, scale -47..+21 ppm.

## 5. Alternatives considered
- **The release's chapter wav from the first trigger**: rejected; the session drifts 3.5-7 s behind the chapter
  timeline (segment gaps), and up to 30 s in the segalign sessions.
- **The 0.227% rescaling**: a bug (frame-rate error), not a property of the wavs; removed.
- **Linear maps with breakpoints for the 13 sessions**: rejected; the drift is uneven (edited pauses), so only
  per-segment placement fits.
- **Dropping the 13 sessions**: they hold ~11.4 h of sub-0 chapter audio and align at r 0.76-0.79.

## 6. Decision
- Default: rebuilt audio per session; segments placed at their `timemeg` using `segmap.csv` where it has the session,
  else `wavmap.csv`; stretches without audio become MEG + TextGrid trials. No option restores the chapter wav as
  shipped (it is not what was played).
- Decided by the coordinator/user on 2026-11-21/22 (notes §4-5b); grade **medium** (software segment triggers via the
  authors' events, no audio channel), accepted by the user 2026-11-24; tier low.

## 7. Caveats
- The maps are fitted on the audio-vs-annotation match, and the annotation TRF test uses the same two signals in a
  different way; neither involves the MEG. The MEG checks (word ERF, artefact at 0 ms, low tier) cover linearly mapped
  sessions only. **No MEG-based check of the segalign sessions exists** (not run: no standardised copy in tmp; the
  run-2 standardisation and validation will be the first).
- Per-segment placement is accurate to the 10 ms envelope frames refined by a parabolic peak (a few ms); the trigger
  of each segment is software (PsychoPy, ~+-3 ms).
- The air-tube delay of the earphones is not reported and not corrected.
- The h5 data (sub-1-32) use wavmap only (Sherlock1 ch 11-12 map linearly).
- `notes.md` says the adaptor treats audio stretches shorter than 60 s as without audio; this report did not re-check
  that rule.
