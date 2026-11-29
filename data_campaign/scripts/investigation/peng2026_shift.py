"""peng2026: low-tier r-vs-shift, feature comparison and mapping per subject (shift_feats.run)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from peng2026_inv import delta_authors, feat_index  # noqa: E402
from shift_feats import run  # noqa: E402


def f(name, authors=False):
    def fn(t):
        k = feat_index(t, name)
        return None if k is None else (k, delta_authors(t) if authors else 0.0)
    return fn


feats = {"mean": f("mean"), "left": f("left"), "right": f("right"), "cued": f("cued"), "other": f("other"),
         "mean_authors": f("mean", True)}
run("peng2026", feats, lambda s, t: "all", max_shift=0.6)
