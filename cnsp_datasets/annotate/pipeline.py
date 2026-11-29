"""
Transcribe and force-align the audio stimuli of a standardised dataset (or of a folder of sound files).

Steps, each cached per stimulus so an interrupted run resumes where it stopped:
  1. whisperx ASR -> <out>/work/<modality>/<name>.asr.json (segments, detected language)
  2. whisperx word alignment (wav2vec2) -> <out>/work/<modality>/<name>.words.json
  3. utterances from the segments (chunking.utterances); the Scicom boundary aligner on them (aligner "fused" or
     "scicom", languages it is trained on) -> <out>/work/<modality>/<name>.scicom.json
  4. one MFA corpus per language of the same utterances, `mfa align` (aligner "fused" or "mfa")
  5. per stimulus: fused word times (fusion.fuse: bias-corrected mean; phones from MFA), then
     <out>/<modality>/textgrid/<name>.TextGrid (tiers words, phones, aligners), <modality>/transcript/<name>.txt,
     <modality>/asr/<name>.json (provenance, whisperx segments, per-word fusion records), a row of
     <out>/annotations.tsv.
A stimulus whose TextGrid exists is skipped. The output is a BIDS derivative of the standardised dataset
(default <root>/derivatives/cnsp_annotations/); cnsp_datasets.reader shows its TextGrids as `textgrid_asr`.
"""
from __future__ import annotations

import datetime
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
import soundfile

from cnsp_datasets.annotate import fusion, mfa, scicom
from cnsp_datasets.annotate.chunking import utterances
from cnsp_datasets.annotate.textgrids import UNKNOWN_WORD, mfa_tiers, stimulus_textgrid
from cnsp_datasets.standardise.default_sink import (BIDS_VERSION, _filename_safe, _git_commit, _read_tsv, _sha1,
                                                    _upsert_tsv, _write_json)
from cnsp_datasets.standardise.iohelpers import textgrid

log = logging.getLogger(__name__)

PIPELINE = "cnsp_annotations"  # the derivative's name (folder under <root>/derivatives)
INDEX = "annotations.tsv"
ALIGNERS = ("fused", "mfa", "scicom")
AUDIO_SUFFIXES = (".wav", ".flac", ".ogg", ".aiff", ".aif")


def dataset_stimuli(root: Path) -> List[dict]:
    """The audio stimuli of a standardised dataset (stimuli.tsv rows of feature `audio`), or of a sound folder."""
    root = Path(root)
    table = root / "stimuli.tsv"
    if table.exists():
        df = _read_tsv(table)
        df = df[df.feature == "audio"]
        return [{"modality": r.modality, "name": r.name, "path": root / r.file, "sha1": r.sha1}
                for r in df.itertuples() if (root / r.file).exists()]
    files = sorted(p for p in root.iterdir() if p.suffix.lower() in AUDIO_SUFFIXES)
    return [{"modality": "audio", "name": p.stem, "path": p, "sha1": None} for p in files]


def _select(stimuli: List[dict], names: Optional[Iterable[str]]) -> List[dict]:
    if not names:
        return stimuli
    from fnmatch import fnmatchcase

    names = list(names)
    return [s for s in stimuli if any(fnmatchcase(s["name"], n) for n in names)]


class Annotator:
    """
    Annotate stimuli into `out`. Transcriber options (model, device, compute_type, batch_size, language, ...) go to
    asr.Transcriber; mfa_models overrides the MFA models ({"acoustic", "dictionary", "g2p"}: names or paths).

    aligner: "fused" (default: MFA and the Scicom aligner, bias-corrected mean of their word times, phones from
    MFA; MFA alone for languages Scicom is not trained on, `scicom_languages`), "mfa" (MFA alone, uncorrected) or
    "scicom" (Scicom alone, uncorrected, words only). scicom_options: size ("turbo" or "large-v3"), device, batch.
    bias_reference: a benchmark corpus whose bias constants to use instead of the pooled ones (fusion.constants).
    """

    def __init__(self, out: Path, language: Optional[str] = None, mfa_models: Optional[dict] = None,
                 mfa_jobs: int = 4, transcriber_options: Optional[dict] = None, source: Optional[Path] = None,
                 aligner: str = "fused", scicom_options: Optional[dict] = None, bias_reference: Optional[str] = None,
                 scicom_languages: Iterable[str] = scicom.LANGUAGES):
        if aligner not in ALIGNERS:
            raise ValueError(f"aligner={aligner!r}: expected one of {ALIGNERS}")
        self.out, self.language, self.source = Path(out), language, source
        self.work = self.out / "work"
        self.mfa_overrides = {k: v for k, v in (mfa_models or {}).items() if v}
        self.mfa_jobs = mfa_jobs
        self.transcriber_options = dict(transcriber_options or {}, language=language)
        self.aligner, self.bias_reference = aligner, bias_reference
        self.scicom_options = {k: v for k, v in (scicom_options or {}).items() if v}
        self.scicom_languages = tuple(scicom_languages)
        self._transcriber = None
        self._scicom = None

    # -- paths -----------------------------------------------------------------------------------------------------

    def _file(self, s: dict, kind: str, ext: str) -> Path:
        return self.out / s["modality"] / kind / f"{_filename_safe(s['name'])}{ext}"

    def _cache(self, s: dict, stage: str) -> Path:
        return self.work / s["modality"] / f"{_filename_safe(s['name'])}.{stage}.json"

    def done(self, s: dict) -> bool:
        return self._file(s, "textgrid", ".TextGrid").exists()

    # -- steps -----------------------------------------------------------------------------------------------------

    @property
    def transcriber(self):
        if self._transcriber is None:
            from cnsp_datasets.annotate.asr import Transcriber

            self._transcriber = Transcriber(**self.transcriber_options)
        return self._transcriber

    @property
    def scicom_aligner(self):
        if self._scicom is None:
            if self._transcriber is not None:  # a 4 GB GPU holds one model at a time
                self._transcriber.release()
            self._scicom = scicom.Aligner(**self.scicom_options)
        return self._scicom

    def aligners_for(self, language: str) -> str:
        """The aligner actually used for a language: "fused" falls back to "mfa" where Scicom is not trained."""
        if self.aligner == "mfa" or language in self.scicom_languages:
            return self.aligner
        if self.aligner == "scicom":
            raise ValueError(f"the Scicom aligner is trained on {self.scicom_languages}, not {language!r}: use "
                             "aligner='mfa' or 'fused' (or scicom_languages=...)")
        log.info("Scicom aligner not trained on %r: MFA alone", language)
        return "mfa"

    def run(self, stimuli: List[dict]) -> List[dict]:
        """Annotate the stimuli not done yet; returns the annotations.tsv rows written in this run."""
        pending = [s for s in stimuli if not self.done(s)]
        log.info("%d stimuli, %d to annotate", len(stimuli), len(pending))
        if not pending:
            return []
        for s in pending:  # ASR model loaded once for all files, then the alignment models
            if not self._cache(s, "asr").exists():
                self._transcribe(s)
        for s in pending:
            if not self._cache(s, "words").exists():
                self._align_words(s)
        by_language: Dict[str, List[dict]] = {}
        for s in pending:
            by_language.setdefault(self._read(s, "words")["language"], []).append(s)
        plan = {language: self.aligners_for(language) for language in by_language}
        for language, group in sorted(by_language.items()):  # Scicom (GPU) before MFA (CPU)
            if plan[language] in ("fused", "scicom"):
                for s in group:
                    if not self._cache(s, "scicom").exists():
                        self._scicom_align(s, language)
        if self._scicom is not None:
            self._scicom.release()
        rows = []
        for language, group in sorted(by_language.items()):
            if plan[language] == "scicom":
                rows += [self._write(s, None, None, None, None, "scicom") for s in group]
            else:
                rows += self._force_align(language, group, plan[language])
        self._write_description()
        return rows

    def _audio(self, s: dict):
        from cnsp_datasets.annotate.asr import load_audio

        return load_audio(s["path"])

    def _read(self, s: dict, stage: str) -> dict:
        return json.loads(self._cache(s, stage).read_text(encoding="utf-8"))

    def _utterances(self, s: dict):
        """The utterances both aligners get (from the whisperx segments)."""
        return utterances(self._read(s, "words")["segments"], soundfile.info(str(s["path"])).duration)

    def _transcribe(self, s: dict) -> None:
        audio = self._audio(s)
        result = self.transcriber.transcribe(audio)
        duration = len(audio) / 16000
        log.info("%s: transcribed %.0f s in %.0f s (%s)", s["name"], duration, result["seconds"], result["language"])
        _write_json(self._cache(s, "asr"), {**result, "duration_s": duration})

    def _align_words(self, s: dict) -> None:
        asr = self._read(s, "asr")
        result = self.transcriber.align(self._audio(s), asr["segments"], asr["language"])
        _write_json(self._cache(s, "words"), {"language": asr["language"], **result})

    def _scicom_align(self, s: dict, language: str) -> None:
        aligner = self.scicom_aligner
        result = aligner.align_utterances(self._audio(s), self._utterances(s), language)
        log.info("%s: Scicom aligner, %d words in %.0f s", s["name"], len(result["words"]), result["seconds"])
        _write_json(self._cache(s, "scicom"), {**aligner.settings(), **result})

    def _force_align(self, language: str, group: List[dict], aligner: str) -> List[dict]:
        models = mfa.models_for(language, **self.mfa_overrides)
        base = self.work / "mfa" / language
        corpus, aligned = base / "corpus", base / "aligned"
        shutil.rmtree(corpus, ignore_errors=True)
        ids = {}
        for k, s in enumerate(group):
            uid = f"s{k:04d}"  # MFA-safe file and speaker name (one speaker per file: per-file adaptation)
            ids[uid] = s
            duration = soundfile.info(str(s["path"])).duration
            folder = corpus / uid
            folder.mkdir(parents=True, exist_ok=True)
            soundfile.write(folder / f"{uid}.wav", self._audio(s), 16000, subtype="PCM_16")
            (folder / f"{uid}.TextGrid").write_text(
                textgrid({uid: [(u.start, u.end, u.text) for u in self._utterances(s)]}, xmax=round(duration, 6)),
                encoding="utf-8")
        t = time.time()
        mfa.align(corpus, aligned, models, num_jobs=self.mfa_jobs, log_path=base / "mfa.log")
        seconds = time.time() - t
        log.info("MFA (%s): %d files in %.0f s", language, len(group), seconds)
        rows = []
        mfa_version = mfa.version()
        for uid, s in ids.items():
            found = list(aligned.rglob(f"{uid}.TextGrid"))
            if not found:
                log.warning("%s: MFA wrote no alignment (see %s); not annotated", s["name"], base / "mfa.log")
                continue
            rows.append(self._write(s, mfa_tiers(found[0].read_text(encoding="utf-8")), models, mfa_version,
                                    seconds / len(group), aligner))
        shutil.rmtree(corpus, ignore_errors=True)  # 16 kHz copies; the MFA output stays for inspection
        return rows

    def _tiers(self, s: dict, language: str, mfa_out: Optional[dict], aligner: str):
        """(tiers, per-word records or None, provenance fields) for the chosen aligner."""
        if aligner == "mfa":
            return mfa_out, None, {}
        sc = self._read(s, "scicom")
        extra = {k: sc[k] for k in ("scicom_model", "scicom_device", "scicom_dtype")}
        extra.update(scicom_unaligned_words=sc["unaligned_words"], scicom_licence=scicom.LICENCE)
        if aligner == "scicom":
            words = [(a, b, fusion.norm_word(w)) for a, b, w in sc["words"] if fusion.norm_word(w)]
            return {"words": words, "phones": []}, None, extra
        bias, label = fusion.constants(language, self.bias_reference)
        tiers, records = fusion.fuse(mfa_out["words"], mfa_out["phones"], [tuple(w) for w in sc["words"]], bias)
        extra.update(fusion_bias=label, **{f"fusion_{k}_{f}": v for k, c in bias.items() for f, v in c.items()},
                     **fusion.summary(records))
        return tiers, records, extra

    def _write(self, s: dict, mfa_out: Optional[dict], models: Optional[dict], mfa_version: Optional[str],
               mfa_seconds: Optional[float], aligner: str) -> dict:
        from cnsp_datasets.annotate import asr

        asr_result, words = self._read(s, "asr"), self._read(s, "words")
        tiers, records, extra = self._tiers(s, words["language"], mfa_out, aligner)
        duration = soundfile.info(str(s["path"])).duration
        n_words = len(tiers["words"])
        n_unk = sum(t == UNKNOWN_WORD for _, _, t in tiers["words"])
        provenance = {
            "source_file": str(Path(s["path"]).relative_to(self.source)) if self.source else str(s["path"]),
            "source_sha1": s["sha1"] or _sha1(Path(s["path"])), "duration_s": round(duration, 6),
            "language": words["language"], **self.transcriber.settings(),
            "align_model": words["align_model"], "aligner": aligner, "aligner_requested": self.aligner,
            **({"mfa_version": mfa_version, **{f"mfa_{k}": v for k, v in models.items()}} if models else {}),
            **extra, "n_words": n_words, "n_unknown_words": n_unk,
            "asr_rtf": round(asr_result["seconds"] / duration, 4),
            **({"mfa_rtf": round(mfa_seconds / duration, 4)} if mfa_seconds is not None else {}),
            "tools": asr.versions(), "cnsp_commit": _git_commit(), "date": datetime.date.today().isoformat(),
        }
        tg = self._file(s, "textgrid", ".TextGrid")
        txt = self._file(s, "transcript", ".txt")
        js = self._file(s, "asr", ".json")
        _write_json(js, {"provenance": provenance, "segments": words["segments"],
                         **({"words": records} if records is not None else {})})
        txt.parent.mkdir(parents=True, exist_ok=True)
        txt.write_text("\n".join(seg["text"].strip() for seg in asr_result["segments"]) + "\n", encoding="utf-8")
        tg.parent.mkdir(parents=True, exist_ok=True)
        tg.write_text(stimulus_textgrid(tiers, duration), encoding="utf-8")  # last: marks the stimulus done
        row = {"modality": s["modality"], "name": s["name"], "textgrid": tg.relative_to(self.out).as_posix(),
               "transcript": txt.relative_to(self.out).as_posix(), "asr": js.relative_to(self.out).as_posix(),
               **{k: v for k, v in provenance.items() if k != "tools"}}
        _upsert_tsv(self.out / INDEX, {"key": f"{s['modality']}/{s['name']}", **row}, key="key")
        log.info("%s: %s, %d words (%d unknown), %d phones", s["name"], aligner, n_words, n_unk,
                 len(tiers["phones"]))
        return row

    def _write_description(self) -> None:
        from cnsp_datasets.annotate import asr

        repo = scicom.REPOS[self.scicom_options.get("size", scicom.DEFAULT_SIZE)]
        _write_json(self.out / "dataset_description.json", {
            "Name": "cnsp_datasets stimulus annotations (automatic transcription and forced alignment)",
            "BIDSVersion": BIDS_VERSION, "DatasetType": "derivative",
            "GeneratedBy": [
                {"Name": "cnsp_datasets", "Description": "python -m cnsp_datasets.annotate", "Commit": _git_commit(),
                 "CodeURL": "https://github.com/Mike-boop/cnsp_datasets"},
                {"Name": "whisperx", "Version": asr.versions().get("whisperx"),
                 "CodeURL": "https://github.com/m-bain/whisperX"},
            ] + ([{"Name": "Montreal Forced Aligner", "Version": mfa.version(),
                   "CodeURL": "https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner"}]
                 if self.aligner != "scicom" else []) +
            ([{"Name": "Where-Words-Begin-and-End Whisper boundary aligner (Scicom-intl)",
               "Version": repo, "CodeURL": f"https://huggingface.co/{repo}",
               "Licence": scicom.LICENCE}] if self.aligner != "mfa" else []),
            "CnspNote": "Model-derived (ASR + forced alignment), not shipped with the dataset; see annotations.tsv "
                        "for the models and settings per stimulus.",
        })


def annotate(root: str | Path, out: str | Path | None = None, names: Optional[Iterable[str]] = None,
             **options) -> pd.DataFrame:
    """
    Annotate the audio stimuli of the standardised dataset (or sound folder) at `root` into `out` (default
    <root>/derivatives/cnsp_annotations). names: glob patterns selecting stimuli. Other options: Annotator.
    Identical audio (same sha1) is annotated once and copied. Returns annotations.tsv.
    """
    root = Path(root).resolve()
    is_dataset = (root / "stimuli.tsv").exists()
    out = Path(out) if out else (root / "derivatives" / PIPELINE if is_dataset else root / PIPELINE)
    stimuli = _select(dataset_stimuli(root), names)
    unique: Dict[str, dict] = {}
    for s in stimuli:
        unique.setdefault(s["sha1"] or str(s["path"]), s)
    annotator = Annotator(out, source=root if is_dataset else None, **options)
    annotator.run(list(unique.values()))
    for s in stimuli:  # duplicates of an annotated sound
        first = unique[s["sha1"] or str(s["path"])]
        if first is not s and annotator.done(first) and not annotator.done(s):
            _copy(annotator, first, s)
    return _read_tsv(out / INDEX) if (out / INDEX).exists() else pd.DataFrame()


def _copy(annotator: Annotator, src: dict, dst: dict) -> None:
    index = _read_tsv(annotator.out / INDEX).set_index("key")
    row = index.loc[f"{src['modality']}/{src['name']}"].to_dict()
    for kind, ext in (("transcript", ".txt"), ("asr", ".json"), ("textgrid", ".TextGrid")):  # TextGrid last
        target = annotator._file(dst, kind, ext)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(annotator._file(src, kind, ext), target)
        row[kind] = target.relative_to(annotator.out).as_posix()
    row.update(modality=dst["modality"], name=dst["name"], copied_from=src["name"],
               source_file=str(Path(dst["path"]).relative_to(annotator.source)) if annotator.source else
               str(dst["path"]))
    _upsert_tsv(annotator.out / INDEX, {"key": f"{dst['modality']}/{dst['name']}", **row}, key="key")
