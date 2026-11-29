"""The annotation pipeline with stand-ins for whisperx, MFA and the Scicom aligner (none needs to be installed)."""
import importlib.util
import json

import numpy as np
import pytest
import soundfile

from cnsp_datasets import reader
from cnsp_datasets.annotate import fusion, mfa, pipeline, scicom
from cnsp_datasets.annotate.textgrids import read_textgrid
from cnsp_datasets.standardise import default_sink as ds
from cnsp_datasets.standardise.iohelpers import textgrid
from cnsp_datasets.standardise.trial_record import StimulusRecord, TrialRecord
from tests.test_standardise.test_default_sink import _eeg


class FakeTranscriber:
    def __init__(self):
        self.calls = []

    def settings(self):
        return {"asr_model": "fake"}

    def transcribe(self, audio):
        self.calls.append(len(audio))
        return {"language": "de", "seconds": 0.1,
                "segments": [{"start": 0.2, "end": 0.9, "text": " Hallo Welt."}]}

    def align(self, audio, segments, language):
        return {"align_model": "fake-w2v", "seconds": 0.1, "segments": [
            {**segments[0], "words": [{"word": "Hallo", "start": 0.2, "end": 0.5, "score": 0.9},
                                      {"word": "Welt.", "start": 0.55, "end": 0.9, "score": 0.8}]}]}


def fake_align(corpus, output, models, **kw):
    """What `mfa align` writes: one TextGrid per input file, '<speaker> - words/phones' tiers in file time."""
    for tg in corpus.rglob("*.TextGrid"):
        utt = [iv for iv in next(iter(read_textgrid(tg.read_text()).values())) if iv[2]]
        assert utt and utt[0][2] == "Hallo Welt."
        spk = tg.parent.name
        out = output / spk / tg.name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(textgrid({f"{spk} - words": [(0.21, 0.5, "hallo"), (0.55, 0.88, "welt")],
                                 f"{spk} - phones": [(0.21, 0.3, "h"), (0.3, 0.5, "a"), (0.55, 0.88, "v")]}))


@pytest.fixture
def dataset(tmp_path):
    audio = {"fs": 16000, "data": (np.random.default_rng(0).standard_normal(16000) * 0.1).astype(np.float32)[None]}
    other = {"fs": 16000, "data": np.zeros((1, 8000), np.float32)}
    stims = [StimulusRecord("audio", "story_a", lambda: audio, is_attended=True),
             StimulusRecord("audio", "story_copy", lambda: audio),  # same audio, other name
             StimulusRecord("audio", "story_b", lambda: other)]
    sink = ds.DefaultSink(tmp_path / "ds", dataset_name="toy2026", default_task="speech_in_quiet")
    assert sink.save_record(TrialRecord(1, 1, 1, "quiet", "eeg", stims, _eeg))
    sink.finalize()
    return tmp_path / "ds"


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(mfa, "align", fake_align)
    monkeypatch.setattr(mfa, "version", lambda: "3.fake")
    fake = FakeTranscriber()
    monkeypatch.setattr(pipeline.Annotator, "transcriber", property(lambda self: fake))
    return fake


def test_annotate_dataset(dataset, fakes):
    df = pipeline.annotate(dataset, names=["story_a", "story_copy"])
    out = dataset / "derivatives" / pipeline.PIPELINE
    assert sorted(df["name"]) == ["story_a", "story_copy"]
    assert len(fakes.calls) == 1  # identical audio transcribed once
    tiers = read_textgrid((out / "audio/textgrid/story_a.TextGrid").read_text())
    assert list(tiers) == ["words", "phones"]
    assert [w for _, _, w in tiers["words"] if w] == ["hallo", "welt"] and tiers["words"][-1][1] == 1.0
    assert (out / "audio/transcript/story_copy.txt").read_text() == "Hallo Welt.\n"
    row = df.set_index("name").loc["story_a"]
    assert row["language"] == "de" and row["mfa_acoustic"] == "german_mfa" and row["mfa_version"] == "3.fake"
    assert row["source_file"] == "stimuli/audio/story_a.wav" and row["n_words"] == "2"
    assert df.set_index("name").loc["story_copy", "copied_from"] == "story_a"
    assert (out / "dataset_description.json").exists()

    # resumable: nothing is redone
    pipeline.annotate(dataset)  # story_b now; story_a and its copy skipped
    assert len(fakes.calls) == 2

    # the reader sees the annotations next to the shipped features, DefaultSource does not pass them on
    rd = reader.read_dataset(dataset)
    slot = reader.stimuli_long(rd).set_index("name")
    assert slot.loc["story_a", "textgrid_asr"] == out / "audio/textgrid/story_a.TextGrid"
    assert "textgrid_asr" not in reader.read_dataset(dataset, annotations=False).columns.get_level_values(1)
    features = {s.feature_name for t in reader.DefaultSource(dataset).iter_trials() for s in t.stimulus}
    assert features == {"audio"}


def test_stale_annotation_ignored(dataset, fakes, caplog):
    pipeline.annotate(dataset, names=["story_b"])
    soundfile.write(dataset / "stimuli/audio/story_b.wav", np.ones(8000, np.float32) * 0.1, 16000, subtype="FLOAT")
    table = dataset / "stimuli.tsv"
    stim = ds._read_tsv(table)
    stim.loc[stim.name == "story_b", "sha1"] = ds._sha1(dataset / "stimuli/audio/story_b.wav")
    ds._write_tsv(table, stim)
    slot = reader.stimuli_long(reader.read_dataset(dataset)).set_index("name")
    assert "textgrid_asr" not in slot or slot["textgrid_asr"].isna().all()
    assert "other audio" in caplog.text


def test_sound_folder(tmp_path, fakes):
    soundfile.write(tmp_path / "a.wav", np.zeros(16000, np.float32), 16000)
    df = pipeline.annotate(tmp_path)
    assert list(df["name"]) == ["a"] and (tmp_path / "cnsp_annotations/audio/textgrid/a.TextGrid").exists()


def test_models_for():
    assert mfa.models_for("en")["acoustic"] == "english_us_arpa"
    assert mfa.models_for("nl", g2p="/x/g2p.zip")["g2p"] == "/x/g2p.zip"
    with pytest.raises(ValueError):
        mfa.models_for("xx")


def test_package_import_is_torch_free():
    import subprocess
    import sys

    code = ("import sys, cnsp_datasets.annotate, cnsp_datasets.annotate.scicom, cnsp_datasets.annotate.__main__; "
            "print(*(m in sys.modules for m in ('torch', 'whisperx', 'transformers')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False", "False"]


@pytest.mark.skipif(importlib.util.find_spec("whisperx") is None, reason="whisperx not installed")
def test_transcriber_settings():
    from cnsp_datasets.annotate.asr import Transcriber

    t = Transcriber(device="cpu")
    assert t.settings()["compute_type"] == "int8"


class FakeScicom:
    """Stand-in for scicom.Aligner: the utterance words 20 ms later than MFA's (and one extra word)."""

    def __init__(self):
        self.languages = []

    def settings(self):
        return {"scicom_model": "fake-scicom", "scicom_device": "cpu", "scicom_dtype": "float32"}

    def align_utterances(self, audio, utts, language):
        self.languages.append(language)
        assert [u.text for u in utts] == ["Hallo Welt."]
        return {"words": [[0.23, 0.52, "Hallo"], [0.57, 0.9, "Welt."]], "unaligned_words": 0, "seconds": 0.1}

    def release(self):
        pass


@pytest.fixture
def scicom_fake(fakes, monkeypatch):
    fake = FakeScicom()
    monkeypatch.setattr(pipeline.Annotator, "scicom_aligner", property(lambda self: fake))
    return fake


def test_fused_default(dataset, fakes, scicom_fake, monkeypatch):
    monkeypatch.setattr(fakes, "transcribe", lambda audio: {"language": "en", "seconds": 0.1, "segments": [
        {"start": 0.2, "end": 0.9, "text": " Hallo Welt."}]})
    monkeypatch.setattr(mfa, "MODELS", {**mfa.MODELS, "en": mfa.MODELS["de"]})
    df = pipeline.annotate(dataset, names=["story_a"])
    out = dataset / "derivatives" / pipeline.PIPELINE
    row = df.set_index("name").loc["story_a"]
    assert row["aligner"] == "fused" and row["scicom_model"] == "fake-scicom" and row["n_words_both"] == "2"
    assert row["fusion_bias"] == "en:broderick+gwilliams" and row["scicom_licence"] == "CC BY-NC 4.0"
    tiers = read_textgrid((out / "audio/textgrid/story_a.TextGrid").read_text())
    assert list(tiers) == ["words", "phones", "aligners"]
    bias, _ = fusion.constants("en")
    w = bias["onset"]["mfa_weight"]
    expected = w * (0.21 - bias["onset"]["mfa_bias_s"]) + (1 - w) * (0.23 - bias["onset"]["scicom_bias_s"])
    words = [iv for iv in tiers["words"] if iv[2]]
    assert [t for *_, t in words] == ["hallo", "welt"] and words[0][0] == pytest.approx(expected, abs=1e-6)
    assert [t for *_, t in tiers["aligners"] if t] == ["mfa+scicom 21", "mfa+scicom 21"]
    phones = [iv for iv in tiers["phones"] if iv[2]]
    assert phones[0][0] == pytest.approx(words[0][0], abs=1e-6)  # shifted with the word
    records = json.loads((out / "audio/asr/story_a.json").read_text())["words"]
    assert records[0]["mfa"] == [0.21, 0.5] and records[0]["scicom"] == [0.23, 0.52]
    assert scicom_fake.languages == ["en"]


def test_fused_falls_back_to_mfa(dataset, fakes, scicom_fake):
    df = pipeline.annotate(dataset, names=["story_b"])  # German: Scicom not trained on it
    assert df.set_index("name").loc["story_b", "aligner"] == "mfa" and not scicom_fake.languages


def test_scicom_alone(dataset, fakes, scicom_fake):
    with pytest.raises(ValueError):  # German
        pipeline.annotate(dataset, names=["story_b"], aligner="scicom")
    df = pipeline.annotate(dataset, names=["story_b"], aligner="scicom", scicom_languages=["de"])
    out = dataset / "derivatives" / pipeline.PIPELINE
    tiers = read_textgrid((out / "audio/textgrid/story_b.TextGrid").read_text())
    assert [iv for iv in tiers["words"] if iv[2]] == [(0.23, 0.52, "hallo"), (0.57, 0.9, "welt")]
    assert "mfa_version" not in df.columns or df["mfa_version"].isna().all()


def test_fuse():
    bias = {"onset": {"mfa_bias_s": 0.01, "scicom_bias_s": -0.01, "mfa_weight": 0.5},
            "offset": {"mfa_bias_s": 0.0, "scicom_bias_s": 0.0, "mfa_weight": 0.5}}
    mfa_w = [(1.0, 1.4, "the"), (1.5, 2.0, "<unk>"), (2.1, 2.5, "sea")]
    mfa_p = [(1.0, 1.2, "DH"), (1.2, 1.4, "AH0"), (1.5, 2.0, "spn"), (2.1, 2.3, "S"), (2.3, 2.5, "IY1")]
    sc_w = [(0.98, 1.41, "The"), (1.52, 2.0, "Xenophon,"), (2.06, 2.5, "sea."), (3.0, 3.3, "again")]
    tiers, rec = fusion.fuse(mfa_w, mfa_p, sc_w, bias)
    assert [r["aligners"] for r in rec] == ["mfa+scicom", "mfa", "mfa+scicom", "scicom"]
    assert rec[0]["start"] == pytest.approx(0.5 * 0.99 + 0.5 * 0.99) and rec[1]["start"] == pytest.approx(1.49)
    assert rec[2]["onset_disagreement_ms"] == pytest.approx(-20.0) and rec[3]["word"] == "again"
    assert tiers["phones"][3][0] == pytest.approx(rec[2]["start"])  # S moves with "sea"
    assert all(a[1] <= b[0] + 1e-9 for a, b in zip(tiers["words"], tiers["words"][1:]))
    assert fusion.summary(rec)["n_words_scicom_only"] == 1
    assert fusion.constants("de")[1] == "none"
    assert fusion.constants("en", "broderick")[0]["onset"]["mfa_bias_s"] > 0
    with pytest.raises(ValueError):
        fusion.constants("en", "nosuchcorpus")


def test_scicom_units():
    assert scicom.units("Hello, [noise] world! <x> 7") == ["Hello,", "world!", "7"]
