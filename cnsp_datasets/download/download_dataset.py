import json

from typing import Dict,  List, Optional, Iterable, Callable, Any
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from cnsp_datasets import registry as dataset_registry
from cnsp_datasets.download import download_helpers
from cnsp_datasets.download.data_downloader import DEFAULT_READ_TIMEOUT, DataDownloader

DEFAULT_MAX_WORKERS = 4  # parallel downloads per dataset; be polite to the repositories
SOURCE_MAX_WORKERS = {
    "zenodo": 3,  # promised to the Zenodo moderators (2026-11-21); see data_campaign/PLAN.md, "Zenodo usage limits"
    "drum": 2,
    "eprints": 1,
    "gitlab_lfs": 3,  # self-hosted lab servers
}
SOURCE_READ_TIMEOUT = {  # seconds a stalled transfer may wait for data (else DEFAULT_READ_TIMEOUT)
    "scidb": 300,  # Science Data Bank often takes > 15 s to start or resume a stream
    "drum": 120,  # DRUM stalls > 15 s under load (LESSONS.md)
}

def _filter(files, include=(), exclude=()):
    """Files whose name matches an `include` glob pattern (all if none), minus those matching an `exclude` one."""
    if include:
        files = [f for f in files if any(fnmatch(f["name"], pat) for pat in include)]
    return [f for f in files if not any(fnmatch(f["name"], pat) for pat in exclude)]


### First define a structure for the download entries (the "downloads" of each dataset.json)

@dataclass(frozen=True)
class Dataset:
    key: str
    source: str
    identifiers: List[str]
    description: str
    url: Optional[str] = None
    exclude: List[str] = field(default_factory=list)
    include: List[str] = field(default_factory=list)
    subdir: str = ""

    def resolve_downloadables(self) -> List[dict]:
        """Files to download after `include`/`exclude`, placed under `subdir` of the download dir if set."""
        files = _filter(self._resolve(), self.include, self.exclude)
        return [{**f, "name": str(Path(self.subdir) / f["name"])} for f in files] if self.subdir else files

    def __post_init__(self):
        sub = Path(self.subdir)
        if sub.is_absolute() or ".." in sub.parts:
            raise ValueError(f"[{self.key}] subdir {self.subdir!r} must be a relative path inside the download dir")

    def _resolve(self) -> List[dict]:
        if self.source == "zenodo":
            getter = download_helpers.doi_to_downloadables_zenodo
            return _gather(getter, self.identifiers)
        if self.source == "dataverse":
            getter = download_helpers.doi_to_downloadables_dataverse
            return _gather(getter, self.identifiers)
        if self.source == "osf":
            getter = download_helpers.doi_to_downloadables_osf
            return _gather(getter, self.identifiers)
        if self.source == "dryad":
            getter = download_helpers.doi_to_downloadables_dryad
            return _gather(getter, self.identifiers)
        if self.source == "deepblue":
            getter = download_helpers.id_to_downloadables_deepblue
            return _gather(getter, self.identifiers)
        if self.source == "openneuro":
            getter = download_helpers.doi_to_downloadables_openneuro
            return _gather(getter, self.identifiers)
        if self.source == "nemar":
            getter = download_helpers.id_to_downloadables_nemar
            return _gather(getter, self.identifiers)
        if self.source == "huggingface":
            getter = download_helpers.id_to_downloadables_huggingface
            return _gather(getter, self.identifiers)
        if self.source == "scidb":
            getter = download_helpers.listing_to_downloadables_scidb
            return _gather(getter, self.identifiers)
        if self.source == "drum":
            getter = download_helpers.id_to_downloadables_drum
            return _gather(getter, self.identifiers)
        if self.source == "eprints":
            getter = download_helpers.id_to_downloadables_eprints
            return _gather(getter, self.identifiers)
        if self.source == "radboud_rdr":
            getter = download_helpers.id_to_downloadables_radboud_rdr
            return _gather(getter, self.identifiers)
        if self.source == "sdr":
            getter = download_helpers.id_to_downloadables_sdr
            return _gather(getter, self.identifiers)
        if self.source == "gitlab_lfs":
            getter = download_helpers.id_to_downloadables_gitlab_lfs
            return _gather(getter, self.identifiers)
        if self.source == "github":
            getter = download_helpers.id_to_downloadables_github
            return _gather(getter, self.identifiers)

        raise ValueError(f"[{self.key}] Unknown source '{self.source}'")

def _gather(getter: Callable[[str], Iterable[dict]], identifiers: List[str]) -> List[dict]:
    files: List[dict] = []
    for ident in identifiers:
        files.extend(getter(ident))
    if not files:
        raise RuntimeError("No files resolved for the provided identifiers.")
    return files


### Now create a function to load the download entries into a dictionary of Dataset objects

def load_registry(path: Optional[str] = None) -> Dict[str, Dataset]:
    """
    Download key -> Dataset: from every dataset.json (cnsp_datasets.registry) by default, or from a JSON file
    {"datasets": {key: entry}} at `path`.
    """
    if path is None:
        registered_datasets = dataset_registry.downloads()
    else:
        with open(path, "r", encoding="utf-8") as f:
            registered_datasets = json.load(f)["datasets"]

    registry: Dict[str, Dataset] = {}
    for key, entry in registered_datasets.items():
        if not isinstance(entry, dict):
            raise ValueError(f"[{key}] dataset entry must be an object.")
        
        source = entry.get("source")
        identifiers = entry.get("identifiers")
        description = entry.get("description", "").strip()
        if isinstance(identifiers, str):
            identifiers = [identifiers]

        url = entry.get("url")

        registry[key] = Dataset(
            key=key,
            source=source,
            identifiers=identifiers,
            description=description,
            url=url,
            exclude=entry.get("exclude", []),
            include=entry.get("include", []),
            subdir=entry.get("subdir", ""),
        )
    return registry


### Finally, create the main function to download a dataset by its download key

def download_dataset(
    dataset_name: str,
    download_dir: str,
    max_workers: Optional[int] = None,
    retries: int = 10,
    skip_existing: bool = False,
    extract_archives: bool = True,
    verify_checksum: bool = False,
    include: Iterable[str] = (),
    exclude: Iterable[str] = (),
    read_timeout: Optional[float] = None,
) -> None:
    """
    Download a named dataset to a specified directory.

    Parameters:
    - dataset_name (str): download key, as in the "downloads" of a dataset.json (usually the dataset name).
    - download_dir (str): Directory to download the dataset into.
    - max_workers (int): Number of parallel download workers (default and cap: SOURCE_MAX_WORKERS, else
      DEFAULT_MAX_WORKERS).
    - retries (int): Number of retries for failed downloads.
    - skip_existing (bool): Skip files that already exist and match the expected checksum.
    - extract_archives (bool): Whether to extract archives after download.
    - verify_checksum (bool): Whether to verify checksums if provided in the metadata.
    - include, exclude (glob patterns on the names as placed, i.e. with the entry's `subdir`): further filters on top of
      the registry entry's own, e.g. a pilot subset
      `exclude=["sub-0[7-9]/*", "sub-1*/*"]`; `include` keeps only matching files.
    - read_timeout (float): seconds a stalled transfer may wait for data (default SOURCE_READ_TIMEOUT, else
      DEFAULT_READ_TIMEOUT).
    """
    registry: Dict[str, Dataset] = load_registry()

    if dataset_name not in registry:
        available = ", ".join(sorted(registry.keys()))
        raise ValueError(f"Dataset '{dataset_name}' is not available. Available datasets are: {available}")
    
    ds = registry[dataset_name]
    cap = SOURCE_MAX_WORKERS.get(ds.source, DEFAULT_MAX_WORKERS)
    max_workers = min(max_workers or cap, cap)
    downloadables = _filter(ds.resolve_downloadables(), include, exclude)  

    download_manager = DataDownloader(
        download_dir,
        max_workers=max_workers,
        retries=retries,
        skip_existing=skip_existing,
        verify_checksum=verify_checksum,
        read_timeout=read_timeout or SOURCE_READ_TIMEOUT.get(ds.source, DEFAULT_READ_TIMEOUT),
    )
    counts = download_manager.download_batch(downloadables)

    if extract_archives:
        download_helpers.extract_archives(download_dir, recursive=True)
    if isinstance(counts, dict) and counts.get("failed"):
        # was a silent success (diliberto2023: 10 files failed with HTTP 429, the adaptor then failed on a missing file)
        raise RuntimeError(f"{counts['failed']} file(s) failed to download into {download_dir}; rerun with "
                           "skip_existing=True (see download_log.tsv)")