"""
Read-only support for the old flat standardised format (FlatSinkV1, removed 2026-11-26): `<root>/<ns_type>/*.fif`
with metadata in `_-_`-separated file names and stimuli in `<root>/<modality>/<name>_-_<feature>.npz`. Kept for
outputs written before the default format (cnsp_datasets.standardise.default_sink); new data use that format and
cnsp_datasets.reader.
"""
import logging
import re
import mne
import numpy as np
import pandas as pd

from abc import ABC, abstractmethod
from functools import partial
from glob import escape as glob_escape
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Tuple

from cnsp_datasets.standardise.trial_record import TrialRecord, StimulusRecord

log = logging.getLogger(__name__)


def _load_npz(fpath: Path) -> dict:
    with np.load(fpath, allow_pickle=True) as npz:
        return {k: npz[k] for k in npz.files}


def _load_text(fpath: Path) -> str:
    return fpath.read_text(encoding="utf-8")


def _load_bytes(fpath: Path) -> bytes:
    return fpath.read_bytes()


def _read_raw_fif(fif_path: Path):
    return mne.io.read_raw_fif(fif_path, preload=False, verbose="ERROR")


def _raise_missing_stim(modality: str, name: str) -> None:
    raise FileNotFoundError(
        f"No saved feature files found for stimulus '{name}' (modality '{modality}')."
    )


class BaseSource(ABC):
    def __init__(
        self,
        save_directory: str | Path,
        fname_separator: str = "_-_",
        assume_first_attended: bool = False,
    ):
        self.root = Path(save_directory)
        self.sep = fname_separator
        self.assume_first_attended = assume_first_attended

        # written zero-padded to 3 digits (`:03d`), so larger numbers have more
        self.re_sub = re.compile(r"^sub-(\d{3,})$")
        self.re_ses = re.compile(r"^ses-(\d{3,})$")
        self.re_trial = re.compile(r"^trial-(\d{3,})$")
        self.re_cond = re.compile(r"^cond-(.+)$")
        self.re_stim = re.compile(r"^([A-Za-z]+)(\d{2})-(.+)$")

    # -----------------------
    # Public API
    # -----------------------

    def iter_trials(self) -> Iterator[TrialRecord]:
        for fif_path in sorted(self._find_fif_files()):
            try:
                yield self._trial_from_fif_path(fif_path)
            except Exception:
                log.exception("[%s] skipping %s", type(self).__name__, fif_path)

    # -----------------------
    # Subclass contract
    # -----------------------

    @abstractmethod
    def _find_fif_files(self) -> Iterable[Path]:
        """Yield all .fif paths under the root directory."""

    # -----------------------
    # Internals
    # -----------------------

    def _parse_tokens_from_fname(self, fname_stem: str) -> Dict[str, Any]:
        parts = fname_stem.split(self.sep)
        if len(parts) < 5:
            raise ValueError(f"Unexpected filename format: {fname_stem}")

        sub_m = self.re_sub.match(parts[0])
        ses_m = self.re_ses.match(parts[1])
        trial_m = self.re_trial.match(parts[2])
        cond_m = self.re_cond.match(parts[3])
        if not (sub_m and ses_m and trial_m and cond_m):
            raise ValueError(f"Missing required tokens in: {fname_stem}")

        stim_tokens = parts[4:-1]
        ns_type = parts[-1]

        stims: List[Tuple[str, int, str]] = []
        for tok in stim_tokens:
            m = self.re_stim.match(tok)
            if not m:
                raise ValueError(f"Unrecognized stimulus token '{tok}' in '{fname_stem}'")
            stims.append((m.group(1), int(m.group(2)), m.group(3)))

        return dict(
            subject=int(sub_m.group(1)),
            session=int(ses_m.group(1)),
            trial=int(trial_m.group(1)),
            condition=cond_m.group(1),
            ns_type=ns_type,
            stim_entries=stims,
        )

    def _trial_from_fif_path(self, fif_path: Path) -> TrialRecord:
        meta = self._parse_tokens_from_fname(fif_path.stem)

        neural_data_fn = partial(_read_raw_fif, fif_path)

        stimuli: List[StimulusRecord] = []
        by_modality: Dict[str, List[Tuple[int, str]]] = {}
        for modality, idx, name in meta["stim_entries"]:
            by_modality.setdefault(modality, []).append((idx, name))

        for modality, items in by_modality.items():
            items.sort(key=lambda x: (x[0], x[1]))
            # files written before the sink fix repeat a stimulus once per feature: keep its first token only
            names = list(dict.fromkeys(name for _, name in items))
            for j, name in enumerate(names):
                feature_files = self._find_feature_files(modality, name)
                if not feature_files:
                    stimuli.append(StimulusRecord(
                        modality=modality,
                        name=name,
                        data_fn=self._missing_stim_fn(modality, name),
                        is_attended=(self.assume_first_attended and j == 0),
                        feature_name=modality,
                    ))
                    continue
                for fpath, feature_name in feature_files:
                    stimuli.append(StimulusRecord(
                        modality=modality,
                        name=name,
                        data_fn=self._make_feature_loader(fpath),
                        is_attended=(self.assume_first_attended and j == 0),
                        feature_name=feature_name,
                    ))

        return TrialRecord(
            subject=meta["subject"],
            session=meta["session"],
            trial=meta["trial"],
            condition=meta["condition"],
            ns_type=meta["ns_type"],
            stimulus=stimuli,
            neural_data_fn=neural_data_fn,
            anat=None,
            structural_data_fn=None,
            behavioural_data_fn=None,
        )

    def _find_feature_files(self, modality: str, name: str) -> List[Tuple[Path, str]]:
        out: List[Tuple[Path, str]] = []
        mod_dir = self.root / "stimuli" / modality
        if not mod_dir.exists():
            return out
        for f in sorted(mod_dir.glob(f"{glob_escape(name)}{self.sep}*")):
            if not f.is_file():
                continue
            feature = f.stem.split(self.sep, 1)[1] if self.sep in f.stem else f.stem
            out.append((f, feature))
        return out

    def _make_feature_loader(self, fpath: Path) -> Callable[[], Any]:
        suffix = fpath.suffix.lower()
        if suffix == ".npz":
            return partial(_load_npz, fpath)
        elif suffix in (".txt", ".textgrid"):
            return partial(_load_text, fpath)
        else:
            return partial(_load_bytes, fpath)

    def _missing_stim_fn(self, modality: str, name: str) -> Callable[[], Any]:
        return partial(_raise_missing_stim, modality, name)


class FlatSourceV1(BaseSource):
    def _find_fif_files(self) -> Iterable[Path]:
        # Flat layout: <root>/<ns_type>/*.fif
        for ns_dir in sorted(self.root.iterdir()):
            if ns_dir.is_dir():
                yield from sorted(ns_dir.glob("*.fif"))

    def _find_feature_files(self, modality: str, name: str) -> List[Tuple[Path, str]]:
        # Flat layout: <root>/<modality>/ (no 'stimuli' subdirectory)
        out: List[Tuple[Path, str]] = []
        mod_dir = self.root / modality
        if not mod_dir.exists():
            return out
        for f in sorted(mod_dir.glob(f"{glob_escape(name)}{self.sep}*")):
            if not f.is_file():
                continue
            feature = f.stem.split(self.sep, 1)[1] if self.sep in f.stem else f.stem
            out.append((f, feature))
        return out

    def iter_stimuli(self) -> Iterator[StimulusRecord]:
        """Yield unique StimulusRecord objects across all trials."""
        seen: set[tuple[str, str, str]] = set()
        for trial in self.iter_trials():
            for stim in trial.stimulus:
                key = (stim.modality, stim.name, stim.feature_name)
                if key in seen:
                    continue
                seen.add(key)
                yield stim

    @staticmethod
    def _get_overview(save_directory: str | Path):
        save_directory = Path(save_directory)
        records = []

        for ns_dir in save_directory.iterdir():
            if not ns_dir.is_dir():
                continue
            ns_type = ns_dir.name

            for fif_file in ns_dir.glob("*.fif"):
                parts = fif_file.stem.split("_-_")

                # Drop trailing ns_type suffix if present (e.g. "..._-_eeg")
                if parts and parts[-1] == ns_type:
                    parts = parts[:-1]

                record_dict = {}
                for part in parts:
                    if "-" in part:
                        key, *values = part.split("-")
                        record_dict[key] = "-".join(values)
                    else:
                        record_dict[part] = None

                record_dict["ns_path"] = str(fif_file)
                record_dict["ns_type"] = ns_type

                # Snapshot audio fields BEFORE mutating record_dict
                audio_fields = {
                    k: v for k, v in record_dict.items()
                    if k.startswith("audio") and v is not None
                }

                modality = "audio"
                feature_dir = save_directory / modality
                for audio_name in audio_fields.values():
                    if not feature_dir.is_dir():
                        continue
                    for feature_file in feature_dir.glob(f"{audio_name}_-_*"):
                        stem = feature_file.stem
                        feature_name = stem.split("_-_", 1)[1] if "_-_" in stem else stem
                        record_dict[f"feature_{feature_name}"] = str(feature_file)

                records.append(record_dict)

        df = pd.DataFrame(records)
        return df