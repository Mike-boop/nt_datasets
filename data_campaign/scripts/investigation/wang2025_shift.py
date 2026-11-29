"""wang2025: low-tier r-vs-shift (+-1 s), regressor comparison per subject, single vs mixed sections (shift_feats)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from shift_feats import run  # noqa: E402

feats = {"played": lambda t: (0, 0.0),
         "female": lambda t: (t["stim_names"].index("single_female"), 0.0) if "single_female" in t["stim_names"] else None,
         "male": lambda t: (t["stim_names"].index("single_male"), 0.0) if "single_male" in t["stim_names"] else None,
         "played_plus190ms": lambda t: (0, 0.19)}
run("wang2025", feats, lambda s, t: "mixed" if t["condition"] == "mixed" else "single", max_shift=1.0, do_map=True)
