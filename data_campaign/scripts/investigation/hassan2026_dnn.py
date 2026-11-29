"""hassan2026 DNN offset scan: data_campaign/scripts/dnn_offsets.py with lags widened to +-1.5 s, all evaluation
trials (attended stream), cached per trial. Usage: hassan2026_dnn.py <out_dir> <standardised_dir> [name]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # data_campaign/scripts (dnn_offsets)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository
import numpy as np  # noqa: E402

import dnn_offsets as d  # noqa: E402
from cnsp_datasets.standardise.flat_sink import FlatSourceV1  # noqa: E402

d.MAX_LAG_S, d.MAX_TRIALS = 1.5, 100000
d.LAGS = np.arange(-round(d.MAX_LAG_S * d.FS), round(d.MAX_LAG_S * d.FS) + 1)
out, std = sys.argv[1], sys.argv[2]
name = sys.argv[3] if len(sys.argv) > 3 else "hassan2026"
d.DATASETS[name] = lambda: [r for r in FlatSourceV1(std, assume_first_attended=True).iter_trials()
                            if r.condition == "main"]
d.run(name, out)
