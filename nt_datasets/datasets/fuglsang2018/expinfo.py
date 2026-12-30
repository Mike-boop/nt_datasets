"""
Read the `expinfo` MATLAB table stored next to the FieldTrip `data` struct in the original S<sub>.mat files.

A table is an MCOS object: the variable is an opaque reference (object id), and its properties are stored in the
file's subsystem (a nameless uint8 variable that holds a MAT stream with a `FileWrapper__` cell array: metadata,
then the property values). scipy reads both but does not resolve the reference, so the metadata is decoded here
(format version 2-4: names, class / object / property tables). Only tables saved in the pre-R2018 layout
(properties `data`, `nrows`, `varnames`, ...; the one in this release) are supported.
Uses scipy's private `scipy.io.matlab._mio5.MatFile5Reader` (scipy is pinned; tests/test_datasets/
test_g2_fuglsang2018.py writes and reads a toy table).
"""
from __future__ import annotations

import io
from typing import Dict, List, Tuple

import numpy as np
from scipy.io.matlab._mio5 import MatFile5Reader

MX_OPAQUE, MX_UINT8 = 17, 9


def read_table(path: str, name: str = "expinfo") -> Dict[str, list]:
    """
    {column name: values} of the MATLAB table variable `name`: numeric columns as lists of int (all values whole,
    as MATLAB's doubles) or float, cellstr columns as lists of str ('' for an empty cell).
    The large variables before it are skipped, not read.
    """
    object_id, blob = None, None
    with open(path, "rb") as f:
        reader = MatFile5Reader(f, squeeze_me=False, struct_as_record=True, chars_as_strings=True)
        reader.initialize_read()
        f.seek(128)
        while not reader.end_of_stream():
            hdr, next_pos = reader.read_var_header()
            if hdr.mclass == MX_OPAQUE:
                ref = reader.read_var_array(hdr, process=False)[0]
                if ref["s0"] == name.encode():
                    if ref["s1"] != b"MCOS" or ref["s2"] != b"table":
                        raise ValueError(f"{path}: {name} is a {ref['s2']!r} ({ref['s1']!r}), not an MCOS table")
                    object_id = _object_id(np.asarray(ref["arr"]).ravel())
            elif hdr.mclass == MX_UINT8 and hdr.name in (b"", None):
                blob = np.asarray(reader.read_var_array(hdr, process=False)).ravel().tobytes()
            f.seek(next_pos)
    if object_id is None:
        raise KeyError(f"{path}: no MATLAB table named {name}")
    if blob is None:
        raise ValueError(f"{path}: no MCOS subsystem data")
    cells = _subsystem_cells(blob)
    return _table_columns(_properties(cells, object_id), path)


def _object_id(ref: np.ndarray) -> int:
    """Object id from an opaque reference: [0xDD000000, ndims, dims..., object ids..., class id]; one object."""
    if ref[0] != 0xDD000000:
        raise ValueError("not an MCOS object reference")
    ndims = int(ref[1])
    if int(np.prod(ref[2:2 + ndims])) != 1:
        raise ValueError("object arrays are not supported")
    return int(ref[2 + ndims])


def _subsystem_cells(blob: bytes) -> list:
    """The FileWrapper__ cells of the subsystem: [metadata (uint8), ..., property values, ...]."""
    stream = io.BytesIO(b"MATLAB 5.0 MAT-file".ljust(116, b" ") + bytes(8) + blob[:4] + blob[8:])
    reader = MatFile5Reader(stream, squeeze_me=False, struct_as_record=True, chars_as_strings=True)
    reader.initialize_read()
    stream.seek(128)
    hdr, _ = reader.read_var_header()
    wrapper = reader.read_var_array(hdr, process=True)[0, 0]["MCOS"][0]
    if wrapper["s2"] != b"FileWrapper__":
        raise ValueError(f"unexpected subsystem content {wrapper['s2']!r}")
    return list(np.asarray(wrapper["arr"]).ravel())


def _properties(cells: list, object_id: int) -> Dict[str, object]:
    """
    {property: value} of one object, from the metadata in cells[0]: uint32 version and name count, 8 region
    offsets, the names (NUL-terminated), then the class, segment-1, object and segment-2 tables. Each object row
    is (class, 0, 0, segment-1 id, segment-2 id, dependency id); a segment is n_props, then (name, type, value)
    triples, padded to 8 bytes. Type 0: value names a string, 1: value is cells[value + 2], 2: a literal.
    """
    meta = np.asarray(cells[0]).ravel().tobytes()
    head = np.frombuffer(meta[:40], "<u4")
    if not 2 <= head[0] <= 4:
        raise ValueError(f"unsupported MCOS metadata version {head[0]}")
    offsets = head[2:10]
    names: List[str] = []
    pos = 40
    for _ in range(int(head[1])):
        end = meta.index(b"\x00", pos)
        names.append(meta[pos:end].decode("utf-8"))
        pos = end + 1
    objects = np.frombuffer(meta[offsets[2]:offsets[3]], "<u4").reshape(-1, 6)
    _, _, _, seg1, seg2, _ = objects[object_id]
    props: Dict[str, object] = {}
    for region, seg in ((meta[offsets[1]:offsets[2]], seg1), (meta[offsets[3]:offsets[4]], seg2)):
        if seg:
            for prop, kind, value in _segment(region, int(seg)):
                props[names[prop - 1]] = (names[value - 1] if kind == 0 else cells[value + 2] if kind == 1
                                          else value)
    return props


def _segment(region: bytes, index: int) -> List[Tuple[int, int, int]]:
    """(name, type, value) triples of segment `index` (segment 0 is an empty placeholder)."""
    words = np.frombuffer(region, "<u4")
    pos = 0
    for _ in range(index):
        n = int(words[pos])
        pos += 1 + 3 * n
        pos += pos % 2  # 8-byte padding
    n = int(words[pos])
    return [tuple(int(v) for v in words[pos + 1 + 3 * k: pos + 4 + 3 * k]) for k in range(n)]


def _table_columns(props: Dict[str, object], path: str) -> Dict[str, list]:
    if not {"data", "varnames", "nrows"} <= set(props):
        raise ValueError(f"{path}: unsupported table layout (properties {sorted(props)})")
    nrows = int(np.asarray(props["nrows"]).ravel()[0])
    varnames = [str(np.asarray(v).ravel()[0]) for v in np.asarray(props["varnames"]).ravel()]
    columns = np.asarray(props["data"]).ravel()
    out: Dict[str, list] = {}
    for var, col in zip(varnames, columns):
        col = np.asarray(col)
        if col.dtype == object:  # cellstr
            values = [str(c.ravel()[0]) if np.asarray(c).size else "" for c in col.ravel()]
        elif col.dtype.kind in "biuf" and col.ndim == 2 and col.shape[1] == 1:
            x = col.ravel()
            values = [int(v) for v in x] if np.all(x == np.round(x)) else [float(v) for v in x]
        else:
            raise ValueError(f"{path}: column {var} has unsupported type {col.dtype} {col.shape}")
        if len(values) != nrows:
            raise ValueError(f"{path}: column {var} has {len(values)} rows, expected {nrows}")
        out[var] = values
    return out
