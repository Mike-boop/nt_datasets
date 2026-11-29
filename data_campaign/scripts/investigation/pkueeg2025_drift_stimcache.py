"""Precompute run.py's stimulus cache, one story per process (keeps scipy's FFT plan cache small). Usage: stimcache.py <story>"""
import sys
sys.argv, story = sys.argv[:1], int(sys.argv[1])
import pkueeg2025_drift_run as run  # noqa: E402
ad = run.A.ADAPTOR(f"{run.D}/download")
r = next(r for r in ad.parse() if r.subject == 1 and int(r.stimulus[0].name.split("-")[1]) == story)
run.stim_features(r, story)
print("story", story, "cached")
