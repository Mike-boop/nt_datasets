# li2022 alignment

The adaptor's default onset is the S marker + 0.216 s (`ONSET_CORRECTION_S` in `adaptor.py`), from the DNN
match-mismatch scan below; `onset="marker"` keeps the S marker. Report: `../investigation/report.md`.

| file | what |
|---|---|
| `dnn_offsets.csv` | DNN offset d (s, sound after the S marker) per subject and 8-trial block and per recording file, 95% CI (trial bootstrap), z |
| `dnn_summary.json` | population offset (0.2159 s, CI 0.2101-0.2194), subject median, ignored-talker offset, applied value, early-vs-late drift |
| `markers.py` | marker table from the raw `.mat` files: S/E/D positions, (E - S) - wav duration, 20 ms grid |
| `prep.py` | 128 Hz EEG cache per subject and trial (S - pad .. S + wav + pad) from the raw `.mat` files |
| `dnn_scan.py` | per-trial lag scan, d = -2..+2 s, attended / ignored / two mismatched wavs, accou2023 classifier `fs128_1020-64_broadband` (path: env `CNSP_CLASSIFIER`, default `playground/accou2023/classifiers/` in the checkout) |
| `dnn_analyse.py` | per-subject and population offsets (`dnn_summary.json` in the scan folder; the one here is a summary of it), per-trial offsets and z, correlation with the marker duration error |
| `dnn_blocks.py` | offsets per 8-trial block and per file (writes `dnn_blocks.csv`, copied here as `dnn_offsets.csv`) |
| `dnn_scan_hrtf.py`, `dnn_hrtf_analyse.py` | the same scan with the as-played HRTF stimuli (13 subjects) |

These are the scripts of 2026-11-24 (run from `tmp/review/scripts/li2022/`), moved here with machine paths removed;
they read the raw download (`<extracted>/S<k>/...`, `clean/`) and take every path as an argument. Run them from the
repository root with `python -I`, e.g.

    python -I cnsp_datasets/datasets/li2022/alignment/markers.py <extracted> <out>
    python -I cnsp_datasets/datasets/li2022/alignment/prep.py <extracted> <cache>
    python -I cnsp_datasets/datasets/li2022/alignment/dnn_scan.py <extracted> <cache> <scan_dir>
    python -I cnsp_datasets/datasets/li2022/alignment/dnn_analyse.py <scan_dir> <out>/markers.csv <fig_dir>
    python -I cnsp_datasets/datasets/li2022/alignment/dnn_blocks.py <scan_dir> <out>/markers.csv <fig_dir>
