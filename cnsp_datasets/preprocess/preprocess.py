"""The old dict-style entry point, kept for existing callers; new code uses cnsp_datasets.preprocess.Pipeline."""
import warnings
from typing import Callable

from cnsp_datasets.preprocess.pipeline import as_pipeline, matches_neural, matches_stimulus
from cnsp_datasets.standardise.trial_record import TrialRecord


def apply_preproc_pipeline(
    record: TrialRecord,
    pipeline: dict[str, list[Callable]],
    on_missing_key: str = "ignore",
) -> TrialRecord:
    """
    Lazily preprocess `record` with {stream key: [steps]} (key: a datatype/montage such as "eeg", or a stimulus
    feature name such as "audio"); same as Pipeline, with each key as the steps' `on`. on_missing_key: what to do
    with a key no stream matches ("ignore", "warn" or "raise").
    """
    for key in pipeline:
        probe = type("Probe", (), {"on": key})()
        found = matches_neural(probe, record.ns_type) or any(matches_stimulus(probe, s.feature_name)
                                                             for s in record.stimulus)
        if not found:
            msg = f"pipeline key {key!r} matches no stream of the record"
            if on_missing_key == "raise":
                raise KeyError(msg)
            if on_missing_key == "warn":
                warnings.warn(msg)
    return as_pipeline(pipeline)(record)
