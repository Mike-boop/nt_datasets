"""
Shared vocabulary for condition factors (TrialRecord.factors) and stimulus roles (StimulusRecord.role).

Adaptors split condition labels into factors themselves (e.g. "competing_fL_5dB_av_sin" -> attend_side="left",
tmr_db=5, presentation="audiovisual", noise_type=..., snr_db=...), using these names so that every dataset spells
the same thing the same way. Names outside FACTORS are allowed (logged once); a known name with a value of the
wrong type raises. None / NaN means not applicable (written as n/a). The sink records each factor's type in
scans.json, and cnsp_datasets.reader returns typed columns.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict

log = logging.getLogger(__name__)

# name -> (type, description); the type is one of "str", "int", "float", "bool"
FACTORS: Dict[str, tuple] = {
    "attend_side": ("str", "side of the attended talker: left / right / front / ... (n/a if attention switches)"),
    "attend_talker": ("str", "identity of the attended talker: male / female / a talker id"),
    "n_talkers": ("int", "number of competing talkers presented"),
    "tmr_db": ("float", "target-to-masker ratio between competing talkers, dB"),
    "snr_db": ("float", "speech-to-noise ratio against background noise (not other talkers), dB"),
    "noise_type": ("str", "kind of background noise: babble / stationary / speech_shaped / music / ..."),
    "presentation": ("str", "modality of presentation: audio / audiovisual / audiotactile"),
    "vocoder_channels": ("int", "noise-vocoder channels (n/a: unprocessed speech)"),
    "reverb": ("str", "acoustics: dry / reverberant / a T60 description"),
    "language": ("str", "language relative to the listener: native / foreign / a language code"),
    "spatialisation": ("str", "how talkers were spatialised: diotic / dichotic / hrtf / free_field"),
    "attend_instrument": ("str", "instrument the listener attends to in music: guitar / piano / cello / ..."),
    "ensemble": ("str", "music played together: solo / duo / trio"),
}

# stimulus roles: role in the trial as a whole; switches within a trial are events (trial_type attention_switch)
ROLES = {
    "attended": "attended for the whole trial",
    "ignored": "ignored for the whole trial",
    "attended_initially": "attended at the start of a trial with attention switches",
    "ignored_initially": "ignored at the start of a trial with attention switches",
    "background": "background noise or another non-speech masker",
    "mixture": "the sum of the trial's streams as played, its parts listed with their own roles",
}

_PY_TYPES = {"str": (str,), "int": (int,), "float": (int, float), "bool": (bool,)}
_warned: set = set()


def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def value_type(v: Any) -> str:
    """'bool', 'int', 'float' or 'str' for a factor value (numpy scalars included)."""
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        v = v.item()
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    return "str"


def check_factors(factors: Dict[str, Any]) -> Dict[str, str]:
    """Validate factor values; return {name: type} ("str"/"int"/"float"/"bool") of the typed ones."""
    types = {}
    for name, value in factors.items():
        if name in FACTORS:
            expected = FACTORS[name][0]
            if not _missing(value):
                got = value_type(value)
                if not (got == expected or (expected == "float" and got == "int")):
                    raise ValueError(f"factor {name}={value!r} should be {expected}, not {got}")
            types[name] = expected
        else:
            if name not in _warned:
                log.info("factor %r is not in the shared vocabulary (cnsp_datasets.standardise.factors)", name)
                _warned.add(name)
            if not _missing(value):  # a missing value does not fix the type
                types[name] = value_type(value)
    return types


def check_role(role: str) -> str:
    if role not in ROLES:
        raise ValueError(f"stimulus role {role!r}: expected one of {sorted(ROLES)}")
    return role
