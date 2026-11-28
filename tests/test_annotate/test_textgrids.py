import pytest

from cnsp_datasets.annotate.textgrids import find_tier, labelled, mfa_tiers, read_textgrid, stimulus_textgrid
from cnsp_datasets.standardise.iohelpers import textgrid

SHORT = '''File type = "ooTextFile"
Object class = "TextGrid"

0
2.5
<exists>
2
"IntervalTier"
"spk - words"
0
2.5
3
0
0.4
""
0.4
1.2
"hallo"
1.2
2.5
"<unk>"
"TextTier"
"marks"
0
2.5
1
1.0
"a ""quoted"" [1] 3"
'''


def test_round_trip_long_format():
    tiers = {"words": [(0.1, 0.5, 'say "hi"'), (0.7, 1.0, "x [2]")], "phones": [(0.1, 0.3, "S"), (0.3, 0.5, "EY1")]}
    back = read_textgrid(textgrid(tiers, xmax=2.0))
    assert list(back) == ["words", "phones"]
    assert labelled(back["words"]) == tiers["words"]
    assert back["words"][-1] == (1.0, 2.0, "")  # gap filler up to xmax
    assert labelled(back["phones"]) == tiers["phones"]


def test_short_format_and_point_tiers():
    tiers = read_textgrid(SHORT)
    assert list(tiers) == ["spk - words"]  # point tier skipped
    assert find_tier(tiers, "words")[1] == (0.4, 1.2, "hallo")
    with pytest.raises(KeyError):
        find_tier(tiers, "phones")


def test_mfa_tiers_drop_silence_keep_unknown():
    tg = textgrid({"s0000 - words": [(0.0, 0.3, ""), (0.3, 0.8, "ja"), (0.8, 1.0, "<unk>")],
                   "s0000 - phones": [(0.0, 0.3, "sil"), (0.3, 0.5, "j"), (0.5, 0.8, "a"), (0.8, 1.0, "spn")]})
    out = mfa_tiers(tg)
    assert out["words"] == [(0.3, 0.8, "ja"), (0.8, 1.0, "<unk>")]
    assert [p for _, _, p in out["phones"]] == ["j", "a", "spn"]


def test_stimulus_textgrid_convention():
    text = stimulus_textgrid({"phones": [(0.2, 0.3, "a")], "words": [(0.2, 0.3, "a")]}, duration=5.0)
    tiers = read_textgrid(text)
    assert list(tiers) == ["words", "phones"]  # repository order
    assert tiers["words"][0] == (0.0, 0.2, "") and tiers["words"][-1][1] == 5.0
    assert 'xmax = 5.0' in text.splitlines()[4]


def test_not_a_textgrid():
    with pytest.raises(ValueError):
        read_textgrid('"something" "else"')
