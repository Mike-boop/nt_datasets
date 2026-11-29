"""Framework fixes from run 2 (2026-11-28): macOS archive metadata, 429 backoff, failed downloads reported."""
import os
import zipfile

import pytest

from cnsp_datasets.download.data_downloader import MAX_RETRY_AFTER, _HTTPError, _retry_delay
from cnsp_datasets.download.download_helpers import extract_archives, is_macos_metadata
from cnsp_datasets.standardise.adaptor import BaseAdaptor


def test_macos_metadata_is_not_extracted(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("R2262/data.mat", "x")
        z.writestr("__MACOSX/R2262/._data.mat", "junk")
        z.writestr("stimuli/._male_1.wav", "junk")
        z.writestr("stimuli/male_1.wav", "wav")
    extract_archives(str(tmp_path))
    found = sorted(os.path.relpath(os.path.join(d, f), tmp_path) for d, _, fs in os.walk(tmp_path) for f in fs)
    assert found == ["R2262/data.mat", "stimuli/male_1.wav"]
    assert is_macos_metadata("__MACOSX/x") and is_macos_metadata("a/._b") and not is_macos_metadata("a/b")


def test_sorted_glob_skips_macosx(tmp_path):
    for p in ("R1/x.mat", "__MACOSX/R1/x.mat"):
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text("")
    assert BaseAdaptor.sorted_glob(tmp_path, "**/x.mat") == [str(tmp_path / "R1/x.mat")]


def test_find_one_ignores_macosx(tmp_path):
    from cnsp_datasets.datasets.simon_base.common import find_one
    for p in ("stimuli/s", "__MACOSX/stimuli/s"):
        (tmp_path / p).mkdir(parents=True)
    assert find_one(os.path.join(tmp_path, "**", "stimuli", "s")) == os.path.join(tmp_path, "stimuli", "s")


def test_429_without_retry_after_backs_off_for_minutes():
    assert 30 <= _retry_delay(_HTTPError(429), 1) < 32
    assert _retry_delay(_HTTPError(429), 10) <= MAX_RETRY_AFTER + 1
    assert _retry_delay(_HTTPError(500), 1) < 4


def test_failed_files_raise_after_the_batch(tmp_path, monkeypatch):
    """The downloader used to return success with failed files (diliberto2023, OSF HTTP 429)."""
    import importlib
    dd = importlib.import_module("cnsp_datasets.download.download_dataset")
    monkeypatch.setattr(dd, "load_registry", lambda path=None: {"x": dd.Dataset("x", "osf", ["id"], "")})
    monkeypatch.setattr(dd.Dataset, "resolve_downloadables", lambda self: [])
    monkeypatch.setattr(dd.DataDownloader, "download_batch",
                        lambda self, f: {"downloaded": 3, "skipped": 0, "failed": 2})
    with pytest.raises(RuntimeError, match="2 file"):
        dd.download_dataset("x", str(tmp_path), extract_archives=False)
    monkeypatch.setattr(dd.DataDownloader, "download_batch", lambda self, f: {"downloaded": 3, "failed": 0})
    dd.download_dataset("x", str(tmp_path), extract_archives=False)


def test_zip_with_unsupported_compression_falls_back(tmp_path, monkeypatch):
    """zipfile cannot read Deflate64 (vanheusden2020): extract_archives hands such zips to Info-ZIP unzip / bsdtar."""
    import cnsp_datasets.download.download_helpers as dh
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("x.txt", "x")
    calls = []

    def unsupported(self, *a, **k):
        raise NotImplementedError("That compression method is not supported")
    monkeypatch.setattr(zipfile.ZipFile, "extractall", unsupported)
    monkeypatch.setattr(dh, "_extract_unsupported_zip", lambda archive, target: calls.append((archive, target)))
    dh.extract_archives(str(tmp_path))
    assert calls == [(str(tmp_path / "a.zip"), str(tmp_path))]


def test_unsupported_zip_extractor_uses_unzip(tmp_path):
    import shutil
    import cnsp_datasets.download.download_helpers as dh
    if shutil.which("unzip") is None:
        pytest.skip("no unzip")
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("d/x.txt", "x")
        z.writestr("__MACOSX/d/._x.txt", "junk")
    dh._extract_unsupported_zip(str(tmp_path / "a.zip"), str(tmp_path / "out"))
    assert (tmp_path / "out/d/x.txt").read_text() == "x" and not (tmp_path / "out/__MACOSX").exists()
