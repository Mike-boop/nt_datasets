"""
Archive extraction for the fetch scripts, built on the repo's `download/download_helpers.py` (macOS metadata skipped,
tar 'data' filter, Deflate64 zips via unzip/bsdtar, RAR via bsdtar). No code from an archive is run.

usage:
  fetch_tools.py extract <dir> [--skip NAME ...] [--per-zip] [--recursive]
      extract the archives directly in <dir> in place (each kept: a `.extracted_<name>` marker makes a rerun skip it);
      --per-zip puts each into a folder named after it; --recursive also extracts archives found in the output.
  fetch_tools.py usercopy <user copy> <out dir> [--flatten]
      take a read-only user copy into <out dir>: archives are extracted from the user folder into <out dir> (nothing is
      ever written into the user folder), other files are copied (rerun: same-size files are skipped). --flatten puts
      every file directly into <out dir> by its basename (vanheusden2020's layout).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runlib  # noqa: E402

sys.path.insert(0, runlib.settings()["CNSP_REPO"])
from cnsp_datasets.download import download_helpers as dh  # noqa: E402

SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".rar")


def is_archive(path: Path) -> bool:
    return path.is_file() and not path.name.startswith(".") and path.name.endswith(SUFFIXES)


def extract_one(archive: Path, target: Path) -> None:
    """Extract one archive into `target` (created); the archive is not modified or deleted."""
    target.mkdir(parents=True, exist_ok=True)
    name = archive.name
    if name.endswith(".zip"):
        try:
            with zipfile.ZipFile(archive) as z:
                z.extractall(target, members=[m for m in z.namelist() if not dh.is_macos_metadata(m)])
        except NotImplementedError:  # compression Python cannot read (Deflate64)
            dh._extract_unsupported_zip(str(archive), str(target))
    elif name.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archive, "r:*") as t:
            t.extractall(target, members=[m for m in t if not dh.is_macos_metadata(m.name)], filter="data")
    elif name.endswith(".rar"):
        dh._extract_bsdtar([str(archive)], str(target))
    else:
        raise ValueError(f"not an archive: {archive}")


def stem(name: str) -> str:
    for s in (".tar.gz", ".tgz", ".tar", ".zip", ".rar"):
        if name.endswith(s):
            return name[: -len(s)]
    return name


def extract_dir(root: Path, skip=(), per_zip=False, recursive=False) -> list:
    """Extract every archive directly in `root` (and, with `recursive`, those the extraction produced)."""
    done = []
    todo = sorted(p for p in root.iterdir() if is_archive(p))
    while todo:
        archive = todo.pop(0)
        marker = archive.with_name(f".extracted_{archive.name}")
        if archive.name in skip or marker.exists():
            continue
        target = archive.parent / stem(archive.name) if per_zip else archive.parent
        before = {p for p in target.rglob("*") if is_archive(p)} if recursive and target.exists() else set()
        extract_one(archive, target)
        marker.touch()
        done.append(archive.name)
        print("extracted", archive.name, flush=True)
        if recursive:
            todo += sorted(p for p in target.rglob("*") if is_archive(p) and p not in before and p != archive)
    return done


def usercopy(src: Path, out: Path, flatten=False) -> None:
    src, out = src.resolve(), out.resolve()
    if out == src or src in out.parents:
        raise SystemExit(f"refusing: output {out} is inside the user copy {src}")
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = path.relative_to(src)
        if "__MACOSX" in rel.parts or rel.name.startswith("._"):
            continue
        key = str(rel).replace("/", "__")
        if is_archive(path):
            marker = out / f".extracted_{key}"
            if marker.exists():
                continue
            if flatten:
                with tempfile.TemporaryDirectory(dir=out, prefix=".tmp_") as tmp:
                    extract_one(path, Path(tmp))
                    for f in Path(tmp).rglob("*"):
                        if f.is_file() and not dh.is_macos_metadata(str(f.relative_to(tmp))):
                            shutil.move(str(f), out / f.name)
            else:
                extract_one(path, out / rel.parent)
            marker.touch()
            print("extracted", rel, flush=True)
        else:
            dest = out / (rel.name if flatten else rel)
            if not (dest.exists() and dest.stat().st_size == path.stat().st_size):
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("dir", type=Path)
    e.add_argument("--skip", nargs="*", default=[])
    e.add_argument("--per-zip", action="store_true")
    e.add_argument("--recursive", action="store_true")
    u = sub.add_parser("usercopy")
    u.add_argument("src", type=Path)
    u.add_argument("out", type=Path)
    u.add_argument("--flatten", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "extract":
        extract_dir(a.dir, set(a.skip), a.per_zip, a.recursive)
    else:
        usercopy(a.src, a.out, a.flatten)
    return 0


if __name__ == "__main__":
    sys.exit(main())
