# nt_datasets

Download and standardise publicly available M/EEG datasets of continuous sensory stimulation.

## Quick start

Install from the repository root with `python -m pip install -e .`. To list the available datasets, run

```python
from nt_datasets import registry

print(sorted(registry.catalogue()))
```

See the [download and standardisation example](examples/download_reformat_dataset.py) for a full workflow.

### Upgrading from `cnsp_datasets`

Reinstall the package and replace `cnsp_datasets` with `nt_datasets` in imports and `python -m` commands.
Existing `CNSP_*` environment variables still work. The package checks `~/.config/nt_datasets/` first,
then `~/.config/cnsp_datasets/` for existing `paths.json` and `secrets.json` files unless you set an explicit path.

Documentation of the standard format, alignment and validation: [docs/](docs/README.md).

This resource is possible thanks to the efforts of my co-developers [Constantin Jehn](https://www.neurotech.tf.fau.eu/faudir/constantin-jehn/) (FAU Erlangen-Nürnberg), [Kaja Benz](https://ccns.plus.ac.at/labs/auditory/members/kaja_benz/) (PLU Salzburg) and [Nate Zuk](https://www.natezuk.me/) (University of Nottingham). The tools are currently under active development and the interface is subject to change.

## Downloading datasets:

`nt_datasets` provides a convenient way to obtain publicly-available data. No more manual downloads of large numbers of files or huge archives, and no need to configure separate download clients for the various repositories where relevant datasets are often found. Parallel preprocessing pipelines are currently experimental.
## Standardising datasets

Putting datasets into a common format has several benefits:

- Reduces the amount of custom user code required to actually load/align/process each dataset
- Enables fast replication studies, should one want to cross-check their results against a different dataset
- Enables fast answers to questions such as "what happens if the participants had listened to noisy speech/competing speakers/different voices/music?"
- Enables large-scale analyses across multiple (and, importantly, complementary) imaging modalities

Standardising the datasets comes with challenges, however. First, one must decide on a "standard format" (BIDS, CND, something else?). Sometimes, one encounters a dataset which doesn't quite "fit" into a particular format, requiring an update to that format. This can create a lot of work for you, if you already wrote code that directly loads the data and saves it into the original format: you would have to go back through the code for every single dataset and update it to match the new format.

To solve this, this repository implements a simplified "hexagonal architecture" consisting of three components:

- A `TrialRecord` class: a complete representation of a particular trial in a dataset. This is a _software_ representation that does not depend on the dataset.
- An `Adaptor` class: this contains code which takes a downloaded dataset (in its original format), and produces a sequence of `TrialRecord` objects.
- A `Sinker` class: this contains code for saving (or _sinking_) `TrialRecord` objects to disk. 

The concept is as follows: first, one writes code which downloads the dataset in its original form. Second, they provide an `Adaptor` for that dataset. Third, they call a `Sinker` object on the software representation of the dataset, which saves (or _sinks_) the data to disk in the desired format. If one wants to change or update their choice of standardised format, they simply have to produce a new `Sinker` object.