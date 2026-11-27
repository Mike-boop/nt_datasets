"""
Reference TextGrids (words, phones) for CGN files from the bentum2023 release's per-block XMLs (word and phoneme
sample times at 1 kHz; file time = (st_sample - fid_st_sample) / 1000). Read-only inputs.

    python -I data_campaign/scripts/annotate_cgn_refs.py <XML_INFO/PP1/WORDS> <out_dir> [block glob ...]
"""
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cnsp_datasets.standardise.iohelpers import textgrid  # noqa: E402

words_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
patterns = sys.argv[3:] or ["*_exp-o_bid-*.xml"]
tiers = defaultdict(lambda: {"words": [], "phones": []})
for pat in patterns:
    for f in sorted(words_dir.glob(pat)):
        for w in ET.parse(f).getroot().findall("word"):
            fid, t0 = w.findtext("fid"), int(w.findtext("fid_st_sample"))
            a, b = (int(w.findtext("st_sample")) - t0) / 1000, (int(w.findtext("et_sample")) - t0) / 1000
            tiers[fid]["words"].append((a, b, w.findtext("word_utf8_nocode") or w.findtext("word")))
            for p in w.iter("phoneme"):
                tiers[fid]["phones"].append(((int(p.findtext("st_sample")) - t0) / 1000,
                                             (int(p.findtext("et_sample")) - t0) / 1000, p.findtext("ipa")))
out.mkdir(parents=True, exist_ok=True)
for fid, t in sorted(tiers.items()):
    (out / f"{fid}.TextGrid").write_text(textgrid(t), encoding="utf-8")
    print(fid, len(t["words"]), len(t["phones"]), round(max(b for _, b, _ in t["words"]), 1))
