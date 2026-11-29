# broderick2019_reverse notes

Added 2026-11-29 (user: the reversed-speech condition is its own dataset, sheet row `broderick2018-rev`).

- Data: the Dryad "Natural Speech - Reverse" part of doi:10.5061/dryad.070jc (EEG only, 10 subjects in the
  sheet; same BioSemi 128 + 2 mastoids, 128 Hz CND as the natural part). Readme: "Stimuli correspond directly to
  the stimuli found in the Natural Speech Experiment played in reverse"; EEG time-locked to the speech onset.
- Code: `Broderick2019ReverseAdapter` = `Broderick2019NaturalAdapter(mode="reverse")`. All findings (envelope and
  word mirroring about the wav duration, trial <-> audioNN mapping, ds004408 audio time-reversed as the played
  stimulus) are in `broderick2019_natural/notes.md` ("Reverse").
- Download: no keys of its own; it shares broderick2019_natural's (`broderick2019_natural` = Dryad,
  `broderick2019_natural_audio` = ds004408 wavs placed in `ds004408/`). Run 2 fetches them once into one folder
  used by broderick2019_natural, _reverse, _av and _cocktail.
- Not yet standardised or validated as a separate dataset (run 2, queue D). Expect a weaker envelope TRF than for
  forward speech; the reversed words carry no linguistic content.
