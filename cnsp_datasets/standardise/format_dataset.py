"""
Standardise a download with its dataset's adaptor.

    python -m cnsp_datasets.standardise.format_dataset li2025 DOWNLOAD_DIR OUT_DIR --adaptor-opt onset=none

The layout is the dataset.json `layout` ("trial", the default, or "continuous": one file per recording, trials
as events, standardise/continuous_sink.py); --layout overrides it.
"""
import argparse
import ast
import inspect
from importlib import import_module

import logging

from cnsp_datasets import registry
from cnsp_datasets.log import standardise_log

from cnsp_datasets.standardise.default_sink import DefaultSink
from cnsp_datasets.standardise.continuous_sink import ContinuousSink

LAYOUTS = {"trial": DefaultSink, "continuous": ContinuousSink}

log = logging.getLogger(__name__)


def get_adaptor_class(dataset_name):
    """Return the ADAPTOR of the dataset's adaptor module (`<package>.<dataset_name>.adaptor`)."""
    module_path = registry.adaptor_module(dataset_name)  # also searches $CNSP_DATASET_PACKAGES
    mod = import_module(module_path)

    try:
        adaptor = getattr(mod, "ADAPTOR")
    except AttributeError as e:
        raise AttributeError(
            f"Module '{module_path}' does not define ADAPTOR. "
            f"Please ensure that an ADAPTOR sentinel is defined in '{module_path}.py'."
        ) from e

    return adaptor


def parse_adaptor_opt(opt):
    """Parse one `key=value` option; the value is a Python literal where possible (quote it to force a string)."""
    key, sep, value = opt.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"adaptor option {opt!r} is not of the form key=value")
    try:
        return key, ast.literal_eval(value)
    except (ValueError, SyntaxError, TypeError):
        return key, value


def _sink_kwargs(sinker_handle, dataset_name, standardised_dir, adaptor_kwargs) -> dict:
    """save_directory, plus the dataset name, default task, adaptor options and metadata if the sink takes them."""
    kwargs = {"save_directory": standardised_dir}
    params = inspect.signature(sinker_handle).parameters
    if "dataset_name" in params:
        meta = registry.catalogue().get(dataset_name)
        info = dict(meta.info, title=meta.title) if meta else {}
        kwargs.update(dataset_name=dataset_name, default_task=info.get("task"),
                      adaptor_options=dict(adaptor_kwargs or {}), metadata=info)
    return kwargs


def dataset_layout(dataset_name, layout=None) -> str:
    """`layout` if given, else the dataset.json `layout` (default "trial"); checked against LAYOUTS."""
    if layout is None:
        meta = registry.catalogue().get(dataset_name)
        layout = (meta.info.get("layout") if meta else None) or "trial"
    if layout not in LAYOUTS:
        raise ValueError(f"layout {layout!r}: expected one of {sorted(LAYOUTS)}")
    return layout


def format_dataset(
    dataset_name,
    download_dir,
    standardised_dir,
    sinker_handle=None,
    adaptor_kwargs=None,
    layout=None,
):
    """
    Run the dataset's adaptor (constructed with `adaptor_kwargs`) and save every record with the sink
    (default: the one of the layout, see dataset_layout).
    """
    if sinker_handle is None:
        sinker_handle = LAYOUTS[dataset_layout(dataset_name, layout)]
    with standardise_log(standardised_dir) as log_path:
        log.info("standardise %s from %s with %s (options %s)", dataset_name, download_dir,
                 sinker_handle.__name__, adaptor_kwargs or {})
        Adaptor = get_adaptor_class(dataset_name)
        adaptor = Adaptor(download_dir=download_dir, **(adaptor_kwargs or {}))
        sinker = sinker_handle(**_sink_kwargs(sinker_handle, dataset_name, standardised_dir, adaptor_kwargs))

        n_records = 0
        for record in adaptor.parse():
            sinker.save_record(record)
            n_records += 1
        if not n_records:
            # varano2022 (2026-11-28): a nested archive left unextracted gave an empty standardisation that passed
            # as a success, was then "validated" and its raw pruned
            raise RuntimeError(f"{dataset_name}: the adaptor found no trials under {download_dir}")

        if hasattr(sinker, "finalize"):
            sinker.finalize()

        failed = getattr(sinker, "failed", [])
        log.info("done: %s trials saved, %s failed", getattr(sinker, "n_saved", "?"), len(failed))
    if failed:
        raise RuntimeError(f"{len(failed)} trials could not be saved; tracebacks in {log_path}")


def main(argv=None):
    """Command-line entry point (see the module docstring)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset")
    p.add_argument("download_dir")
    p.add_argument("standardised_dir")
    p.add_argument("--adaptor-opt", action="append", default=[], type=parse_adaptor_opt,
                   metavar="KEY=VALUE",
                   help="keyword argument for the adaptor constructor (repeatable)")
    p.add_argument("--layout", choices=sorted(LAYOUTS), help="override the dataset.json layout (default trial)")
    args = p.parse_args(argv)
    format_dataset(args.dataset, args.download_dir, args.standardised_dir,
                   adaptor_kwargs=dict(args.adaptor_opt), layout=args.layout)


if __name__ == "__main__":
    main()
