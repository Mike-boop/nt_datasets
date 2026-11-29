"""Broderick et al. (2019) reverse speech: the Dryad "Natural Speech - Reverse" part (see broderick2019_natural)."""
from cnsp_datasets.datasets.broderick2019_natural.adaptor import Broderick2019NaturalAdapter


class Broderick2019ReverseAdapter(Broderick2019NaturalAdapter):
    """The natural-speech adaptor in mode "reverse": the natural stimuli played backwards."""

    def __init__(self, download_dir: str, audio_dir: str | None = "ds004408"):
        super().__init__(download_dir, mode="reverse", audio_dir=audio_dir)


ADAPTOR = Broderick2019ReverseAdapter
