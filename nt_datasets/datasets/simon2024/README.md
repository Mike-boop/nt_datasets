# simon2024: listening to music (cello, Danish or Finnish lyrics) and to Danish or Finnish speech (EEG)

EEG of 18 native Danish listeners who heard 70 s excerpts from one loudspeaker 150 cm in front of them. There were
five categories with five excerpts each:
- `MC`: Disney songs with the melody line replaced by a synthetic cello (no lyrics);
- `MD`: the same songs with Danish lyrics;
- `MF`: the same songs with Finnish lyrics;
- `SD`: a Danish audiobook read by a woman;
- `SF`: a Finnish audiobook read by a woman.

The listeners understood Danish but not Finnish.

> **No audio.** The release has only the authors' 128 Hz envelopes, so the data support low-frequency (0.5-8 Hz)
> envelope analyses only. The EEG is the authors' preprocessed version: average reference, ICA-cleaned, 512 Hz.

- **Source:** Zenodo record 7500806, doi:10.5281/zenodo.7500806, "EEG data of continuous listening of music and
  speech" (Simon, Bech, Loquet, Østergaard, 2022). **Licence:** the record does not state one. Cite the paper and
  the record.
- **Paper:** Simon A, Bech S, Loquet G, Østergaard J (2024). Cortical linear encoding and decoding of sounds:
  Similarities and differences between naturalistic speech and music listening. *Eur J Neurosci*
  59(8):2059-2074. doi:10.1111/ejn.16265.

## Size
**18 participants, 430 trials, 7.2 h of stimulus** (60 s of envelope per trial). Each participant has 20-25 trials,
0.33-0.42 h (mean 0.40 h). Trials with large artefacts were removed upstream. Per category:
- MC: 87 trials;
- MD: 88;
- MF: 85;
- SD: 84;
- SF: 86.

This gives 4.3 h of music, 1.4 h of Danish speech and 1.4 h of Finnish speech. The standardised size is about
3.5 GB.

## What is provided
- **EEG (`eeg`):** g.tec g.HIamp, 64 scalp channels (10-10), recorded at 2400 Hz. You get the authors'
  "Preprocessed" data at **512 Hz**, in volts. The authors had already applied these steps in EEGLAB:
  - a 0.5-45 Hz FIR band-pass;
  - re-referencing to the **average** (the original reference cannot be recovered);
  - interpolation of noisy channels (which ones is not shipped, so none are marked bad);
  - SOBI ICA, with eye and noise components removed;
  - downsampling to 512 Hz.

  No EOG, mastoids or digitisation are included. Positions are the `standard_1005` template.
- **Trial window:** each trial runs from 5 s to 70 s of the authors' 70 s epoch, so the EEG is 65 s long. 5 s is
  where the authors' envelope starts (their analysis dropped the first and last 5 s). The envelope is 60 s long, so
  cut the EEG to the envelope at the point of use.
- **Stimuli** (`audio` modality, `envelope` feature, 128 Hz, one channel): one envelope per excerpt, named
  `<category>_<item>`, e.g. `MD_5`. The authors computed it in four steps:
  - 32 gammatone bands from 50 Hz to 20 kHz;
  - the absolute value of the Hilbert transform in each band;
  - a **causal** 0.5-8 Hz Butterworth filter (order 10) at 48 kHz;
  - resampling to 128 Hz and averaging over the bands.

  The envelope is band-passed, so it is zero-mean. By default the adaptor runs the same filter backwards over it,
  which removes the causal filter's delay (see Alignment). Item k is probably the same song in MC, MD and MF (see
  `notes.md` 3), but the release does not say so.
- **Tasks:** `music_listening` (MC, MD, MF), `speech_in_quiet` (SD), `foreign_speech` (SF).
- **Condition factors** (`scans.tsv`):
  - `category`: `music` or `speech`;
  - `language`: `native` or `foreign` (n/a for MC);
  - `lyrics`: true or false (n/a for speech);
  - `item`: the excerpt, 1-5.

  The condition label is the category code.
- **Trial number** is the presentation number (1-30) from the authors' Processed files. The sidecar holds the
  shipped trial index, the category and the item.

## Alignment
- **Onsets** are the shipped ones (`onset_only`). The trials were cut by the authors, and no triggers or events
  are shipped. The trigger source is unknown, and drift cannot be measured.
- **Time base, verified.** The authors' 128 Hz EEG equals this EEG causally filtered and taken from 5.0 s (r = 0.99
  per trial). The envelope was cut at the same 5 s.
- **Envelope delay.** The shipped envelope was filtered causally, and the authors filtered their own 128 Hz EEG the
  same way, so the two matched in their analysis. The EEG here is not causally filtered. Against it, the shipped
  envelope **lags the sound by the filter's group delay**: about 90-140 ms at 2-4 Hz, and 370 ms at 1 Hz. TRF
  latencies read off it are therefore too short by about that much.
  - **Default (`envelope_phase=zero_phase`, since 2026-11-29):** the adaptor applies the same filter backwards.
    That makes the net envelope filter zero-phase (as `filtfilt`) and removes the delay. It is not an estimate
    from the EEG. The backward pass leaves a transient in the last ~1 s of the 60 s envelope.
  - `--adaptor-opt envelope_phase=shipped` gives the envelope exactly as published (causal, ~0.1 s late; see
    `notes.md` 6 and 9).
- **Grade:** see `notes.md` 9.

## Validation
See `notes.md` 9 (low tier, 0.5-8 Hz, average reference, all 18 participants, per category and pooled).
