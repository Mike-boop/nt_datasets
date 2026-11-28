"""
The Montreal Forced Aligner (MFA 3.x), called through its command line. MFA needs Kaldi/OpenFst binaries from
conda-forge, so it lives in its own conda environment (README.md):

    conda create -n mfa -c conda-forge montreal-forced-aligner

The executable is $CNSP_MFA_BIN (or the key CNSP_MFA_BIN of paths.json, see cnsp_datasets.config), else `mfa` on
the PATH. Models and MFA's temporary files go to $CNSP_MFA_ROOT if set (passed to MFA as MFA_ROOT_DIR), else to
MFA's own default (~/Documents/MFA).
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from cnsp_datasets.config import get_path

log = logging.getLogger(__name__)

# whisper language code -> pretrained MFA models (acoustic, dictionary, g2p). Dutch has no MFA-trained model:
# dutch_cv (Common Voice) is the only one, without a G2P model (train one: README.md).
MODELS: Dict[str, Dict[str, Optional[str]]] = {
    "en": {"acoustic": "english_us_arpa", "dictionary": "english_us_arpa", "g2p": "english_us_arpa"},
    "de": {"acoustic": "german_mfa", "dictionary": "german_mfa", "g2p": "german_mfa"},
    "nl": {"acoustic": "dutch_cv", "dictionary": "dutch_cv", "g2p": None},
    "fr": {"acoustic": "french_mfa", "dictionary": "french_mfa", "g2p": "french_mfa"},
    "es": {"acoustic": "spanish_mfa", "dictionary": "spanish_mfa", "g2p": "spanish_spain_mfa"},
}


def executable() -> str:
    """The mfa executable: $CNSP_MFA_BIN, paths.json CNSP_MFA_BIN, or `mfa` on the PATH."""
    configured = get_path("CNSP_MFA_BIN")
    found = str(configured) if configured else shutil.which("mfa")
    if not found or not Path(found).exists():
        raise FileNotFoundError("Montreal Forced Aligner not found: install it with conda (`conda create -n mfa -c "
                                "conda-forge montreal-forced-aligner`) and set CNSP_MFA_BIN=<env>/bin/mfa "
                                "(cnsp_datasets/annotate/README.md)")
    return found


def _env() -> Dict[str, str]:
    """MFA's environment: its conda env's bin first on the PATH (Kaldi/OpenFst binaries), MFA_ROOT_DIR if set."""
    env = dict(os.environ)
    env["PATH"] = str(Path(executable()).parent) + os.pathsep + env.get("PATH", "")
    root = get_path("CNSP_MFA_ROOT")
    if root:
        env["MFA_ROOT_DIR"] = str(root)
    return env


def run(args: List[str], log_path: Optional[Path] = None) -> str:
    """Run `mfa <args>`; output appended to log_path; raises with the log tail on failure."""
    cmd = [executable(), *map(str, args)]
    proc = subprocess.run(cmd, env=_env(), capture_output=True, text=True)
    output = proc.stdout + proc.stderr
    if log_path is not None:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"$ {' '.join(cmd)}\n{output}\n")
    if proc.returncode != 0:
        raise RuntimeError(f"mfa {args[0]} failed ({proc.returncode}):\n{output[-3000:]}")
    return output


def version() -> str:
    return run(["version"]).strip().splitlines()[-1]


def model_path(kind: str, name: str) -> str:
    """A model given by name is downloaded into MFA's model directory once; a path is used as is."""
    if Path(name).exists():
        return str(Path(name).resolve())
    if name not in run(["model", "list", kind]):
        log.info("downloading MFA %s model %s", kind, name)
        run(["model", "download", kind, name])
    return name


def models_for(language: str, acoustic: Optional[str] = None, dictionary: Optional[str] = None,
               g2p: Optional[str] = None) -> Dict[str, Optional[str]]:
    """The MFA models for a whisper language code, each overridable (a name or a path)."""
    defaults = MODELS.get(language, {})
    chosen = {"acoustic": acoustic or defaults.get("acoustic"), "dictionary": dictionary or defaults.get("dictionary"),
              "g2p": g2p or defaults.get("g2p")}
    if not chosen["acoustic"] or not chosen["dictionary"]:
        raise ValueError(f"no default MFA models for language {language!r}: pass acoustic= and dictionary= "
                         f"(defaults exist for {sorted(MODELS)})")
    return chosen


def align(corpus: Path, output: Path, models: Dict[str, Optional[str]], num_jobs: int = 4,
          beam: int = 100, retry_beam: int = 400, log_path: Optional[Path] = None) -> None:
    """
    `mfa align` on a corpus of <speaker>/<file>.wav + .TextGrid (utterance tier); output TextGrids (tiers
    "words", "phones") in `output`. OOV words get pronunciations from the G2P model if there is one, otherwise
    they are aligned as <unk>/spn.
    """
    args = ["align", corpus, model_path("dictionary", models["dictionary"]),
            model_path("acoustic", models["acoustic"]), output, "--clean", "--overwrite", "--no_final_clean",
            "--num_jobs", num_jobs, "--beam", beam, "--retry_beam", retry_beam, "--output_format", "long_textgrid",
            "--use_mp"]
    if models.get("g2p"):
        args += ["--g2p_model_path", model_path("g2p", models["g2p"])]
    run(args, log_path)
