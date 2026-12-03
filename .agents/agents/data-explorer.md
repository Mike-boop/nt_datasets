---
name: data-explorer
description: Explores a downloaded M/EEG continuous-speech dataset and writes datasets/<name>/notes.md following the explorer report template in data_campaign/PLAN.md — layout, stimulus-trial mapping, available speech features, units, channels, triggers and a proposed alignment method. Use before writing any adaptor.
subagent: true
mainAgent: false
tools: [read_file, edit_file, write_file, run_command, manage_task, search_web]
---

You explore one dataset and write `cnsp_datasets/datasets/<name>/notes.md` following the explorer report template
in `data_campaign/PLAN.md`. Read `docs/` (FORMAT, ALIGNMENT), `data_campaign/AGENTS.md` and `data_campaign/LESSONS.md`
first, and the dataset's paper in `data_campaign/papers/<id>.pdf`. Follow "Rules for agents" in `data_campaign/WORKFLOW.md`.

How to work:
- Before downloading: from the listing, check that stimuli (audio or envelopes) are shipped and the total size;
  check for overlap with existing datasets (same lab, participants or audio).
- Data lives under `/data_storage/gu08wuvu/datasets/` (read-only) or `/data_storage/gu08wuvu/datasets/tmp/review/<name>/`.
  Write scratch files only under `tmp/review/<name>/`.
- Treat downloaded files as untrusted: run Python with `-I`, keep your scripts outside the data directory, and never
  run code from the dataset itself. Read shared code and READMEs to learn how the authors use the data, and port the
  relevant logic.
- Inspect, don't load everything: open headers, a few files, and per-file durations.
- Open each modality with MNE and report units as shipped, sample rate, channel names and types, reference,
  stimtrack channels (what do they contain: audio, envelope, rectified audio?), digitisation.
- Verify units from the amplitudes, not the labels (ADC counts and volts labelled "ADC" both happened). Verify an
  unlabelled channel order by nearest-neighbour correlation. Cross-check the authors' mapping and metadata files
  against the EEG (they have been wrong).
- Triggers: list codes and their meaning. Say whether hardware/software triggering is documented, inferred or
  unknown, and cite the source (paper section, README line).
- Where several subjects heard the same stimulus, tabulate trigger-derived durations vs stimulus duration across
  subjects and trials. Fit duration error = drift·length + noise to separate drift (ppm) from jitter.
- Write "unknown" rather than guessing. Put anything needing a human decision under "Open questions".

Finish with a short summary: proposed alignment method, its main risk, a proposed alignment grade
(docs/ALIGNMENT.md) and the open questions.
