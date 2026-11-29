# broderick2019_av notes

Speech-in-noise folder of the Broderick et al. (2019) Dryad package: audio-only (a, runs 1-15), visual-only (v,
16-30) and audiovisual (av, 31-45) runs; word timings only (no audio or envelopes). The mat files' fs field reads
512, but the data are 128 Hz (7680 samples per 60 s run, Readme). Readers shared with broderick2019_natural
(`broderick2019_natural/cnd.py`, see its notes).

## Condition labels checked 2026-11-29 ([investigation/report.md](investigation/report.md))
The a / v / av labels and the video mapping (run k of each condition = `Stimuli/Run<k>`) are correct for all 21
subjects. The test used inter-subject EEG similarity on the same video. A runs share a central/temporal response
with the others' A and AV runs and nothing with V (gain −0.4 vs 16.7 ×1e-3 r). V runs share an occipital response
with V and AV. The visual signature is significant in 21/21 subjects for V and AV, and in 1/21 for A. Content-word
onset TRFs agree: occipital in V and AV, AV > A. The trial-onset response is the same in all three conditions and
cannot tell them apart. The readmes do not describe the split; it exists only in the file names. Open metadata points:
- `dataset.json` participants should be 21, not 45.
- `trial` indexes the video, not the presentation order (randomised, not shipped).
- The ratings file has 22 subjects.

## Restructure 2026-11-25 (not yet re-validated on data)
- BaseAdaptor; sorted glob (unchanged order).
- EEG through `cnd.read_eeg` (key `EEG`; orientation decided by the channel count).
- Word TextGrids through `iohelpers.textgrid` (long format, xmin 0, gaps filled, quotes escaped; overlapping words
  now raise).

**Trial numbers (2026-11-29):** `trial` 1-45 indexes the video within each condition block (a 1-15, v 16-30,
av 31-45; video = `run % 15 or 15`), not the order of presentation, which the paper randomised and the package does
not ship. `dataset.json` participants corrected 45 -> 21 (45 is the run count).
