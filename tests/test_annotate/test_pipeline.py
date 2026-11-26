"""The annotation pipeline with stand-ins for whisperx and MFA (neither needs to be installed)."""
import importlib.util

import numpy as np
import pytest
import soundfile

from cnsp_datasets import reader
from cnsp_datasets.annotate import mfa, pipeline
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

    code = "import sys, cnsp_datasets.annotate; print('torch' in sys.modules, 'whisperx' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


@pytest.mark.skipif(importlib.util.find_spec("whisperx") is None, reason="whisperx not installed")
def test_transcriber_settings():
    from cnsp_datasets.annotate.asr import Transcriber

    t = Transcriber(device="cpu")
    assert t.settings()["compute_type"] == "int8"
