"""accou2023 file helpers: .npz(.gz) reading and .gz decompression clean up after themselves."""
import gzip
import os

import numpy as np

from cnsp_datasets.datasets.accou2023.adaptor import _load_npz, _plain_file


def test_load_npz_plain_and_gz(tmp_path):
    path = tmp_path / "t_a.npz"
    np.savez(path, audio=np.arange(5.0), fs=np.array(64))
    with open(path, "rb") as src, gzip.open(f"{path}.gz", "wb") as dst:
        dst.write(src.read())
    for p in (str(path), f"{path}.gz"):
        d = _load_npz(p)
        assert int(d["fs"]) == 64 and np.array_equal(d["audio"], np.arange(5.0))


def test_plain_file_removes_the_copy(tmp_path):
    gz = tmp_path / "x_eeg.bdf.gz"
    with gzip.open(gz, "wb") as f:
        f.write(b"abc")
    with _plain_file(str(gz)) as plain:
        assert plain.endswith("x_eeg.bdf") and open(plain, "rb").read() == b"abc"
    assert not os.path.exists(plain) and not os.path.exists(os.path.dirname(plain))
    with _plain_file(str(tmp_path / "y.bdf")) as same:
        assert same == str(tmp_path / "y.bdf")


def test_drift_correction_interpolation_option():
    """Default spline; 'linear' matches the authors' linear interpolation on a line; unknown values raise."""
    import pytest

    from cnsp_datasets.datasets.accou2023.adaptor import default_drift_correction
    x = np.vstack([np.random.default_rng(0).standard_normal(50_000), np.arange(50_000.0)])
    brain = np.round(100 + np.arange(47) * 1024 * (1 + 40e-6)).astype(int)  # ~40 ppm drift
    args = (x, brain, 1024, np.arange(47) * 1000, 1000)
    spline, linear = default_drift_correction(*args), default_drift_correction(*args, interpolation="linear")
    assert np.array_equal(spline, default_drift_correction(*args, interpolation="spline"))
    assert spline.shape == linear.shape and not np.allclose(spline[0], linear[0])
    assert np.allclose(linear[1], spline[1])  # both exact on a line
    with pytest.raises(ValueError, match="interpolation"):
        default_drift_correction(*args, interpolation="cubic")


def test_adaptor_passes_interpolation_to_the_eeg_loader(tmp_path, monkeypatch):
    import pytest

    from cnsp_datasets.datasets.accou2023.adaptor import Accou2023Adaptor
    eeg = tmp_path / "sub-001" / "ses-shortstories01" / "eeg"
    eeg.mkdir(parents=True)
    stem = "sub-001_ses-shortstories01_task-listeningActive_run-01"
    (eeg / f"{stem}_events.tsv").write_text("stim_file\ttrigger_file\tsnr\n"
                                            "eeg/audiobook_1.npz.gz\teeg/t_audiobook_1.npz.gz\t100\n")
    (eeg / f"{stem}_eeg.bdf").write_bytes(b"")
    seen = []
    monkeypatch.setattr(Accou2023Adaptor, "_eeg_loader",
                        staticmethod(lambda bdf, trig, truncated=False, interpolation="spline":
                                     seen.append(interpolation)))
    for interpolation in ("spline", "linear"):
        list(Accou2023Adaptor(str(tmp_path), interpolation=interpolation).parse())
    list(Accou2023Adaptor(str(tmp_path)).parse())
    assert seen == ["spline", "linear", "spline"]
    with pytest.raises(ValueError, match="interpolation"):
        Accou2023Adaptor(str(tmp_path), interpolation="cubic")
