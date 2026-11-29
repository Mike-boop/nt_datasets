"""
Objective alignment validation (docs/VALIDATION.md).

- sanity: neural vs stimulus duration, amplitude per channel type (unit errors), flat/NaN channels.
- low: 0.5-8 Hz forward model (envelope -> every channel), cross-validated per subject: held-out encoding r (mean
  over channels) against circular-shift and mismatched-stimulus nulls; per-trial offsets (jitter) and drift.
- mlr / brainstem: forward TRFs of the half-wave-rectified waveform; SNR of the latency window against negative
  lags, against circular-shift nulls.
- coherence (alongside the tiers): stimulus envelope - channel coherency at 128 Hz pooled over each subject's trials,
  against global circular-shift nulls, per subject and pooled over subjects, after rejecting outlier windows (neural
  power > 5x, stimulus power > 20x the trial median; identical for true and null; validate.coherence).
- coherence_hf (alongside the tiers, data at >= 500 Hz): the same with the half-wave-rectified waveform at 500 Hz,
  1 s windows, summarised over 30-200 Hz (COH_HF).
- offset and drift (summary only, validate.offset): lag of each subject's collapsed TRF (0.5-8 Hz GFP; 30-250 Hz
  Hilbert-envelope GFP) against reference templates (accou2023 EEG, schueller2024 MEG), and drift from the per-trial
  offsets (within trials: first vs second half; across trials: trend over elapsed time).

Each subject draws its nulls from independent random streams per check (low, hf, coherence), seeded from the seed
and the subject, so a subject's p-values do not depend on which other checks ran.

Shift convention: an offset of +d s means the neural data fits best when the stimulus (prediction) is delayed by d s.
Per-trial offsets are relative to the subject's model trained on the other trials, so their spread estimates
trial-to-trial jitter; offsets of the two halves of a trial give its clock drift.
"""
import traceback
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.signal import hilbert
from scipy.stats import zscore

from cnsp_datasets.validate import offset as offset_mod
from cnsp_datasets.validate.coherence import COH, COH_HF, pool_trials, rejection_summary, spectrum_stats, trial_coherency
from cnsp_datasets.validate.load import (INTERPOLATE_BADS, NoGoodChannels, bandpass, load_neural, pick_stimulus,
                                         resampled, sidecar_montage, stimulus_feature)
from cnsp_datasets.validate.models import autocorr, convolve, forward_trf, p_value, peak_shift, score, xcorr

# TRFs are fitted over `lags` but only `valid` is plotted and scored: the edges of the fitted window are unreliable
# min_segment: a subject with a single trial (li2025: one ~25 min recording) is cut into up to n_folds contiguous
# segments of at least min_segment s, which then serve as the cross-validation folds
LOW = dict(fs=64, band=(0.5, 8.0), lags=(-0.2, 0.6), valid=(-0.15, 0.5), alpha=1.0, n_folds=5, n_circ=50,
           n_mismatch=20, min_shift=5.0, offset_range=0.5, min_segment=60.0)
# min_fs: the mlr / brainstem tiers run only on data recorded (or shipped) at >= this rate; below it they are not
# run (lower rates gave nominal passes, e.g. zhang2023 at 128 Hz, and band edges above Nyquist at 64 Hz)
HF = dict(fs=1000, lags=(-0.1, 0.1), valid=(-0.075, 0.075), noise=(-0.075, -0.02), n_null=100, min_shift=1.0,
          alpha=1.0, min_fs=500)
TIERS = {
    "mlr": dict(band=(30, 60), window={"eeg": (0.018, 0.045), "meg": (0.018, 0.045)}),
    "brainstem": dict(band=(30, 250), window={"eeg": (0.004, 0.009), "meg": (0.028, 0.045)}),
}
# plausible median channel std after a 1 Hz high-pass, in SI units (V, T, T/m)
UNIT_RANGES = {"eeg": (1e-6, 2e-4), "mag": (1e-14, 1e-11), "grad": (1e-12, 1e-9)}
ALL_TIERS = ("low", "mlr", "brainstem")
# 30-60 / 30-250 Hz responses at 0 ms are stimulus pickup or implant artefacts (armeni2022, gwilliams2023 MEG;
# jehn2025_ci): the brainstem tier is flagged when the subject-mean GFP (re its null median) peaks higher within +-2 ms
# of 0 than in the latency window, and that peak is at least min_peak x the null median
# min_peak x the null median; or when the GFP before the stimulus (pre, -10..-2 ms) already reaches min_peak (a
# response cannot precede the sound; jehn2025_ci's implant artefact starts before 0 ms). The mlr tier is not
# checked: the zero-phase 30-60 Hz filter legitimately smears a strong early response to 0 ms and before
ARTEFACT = dict(window=(-0.002, 0.002), pre=(-0.010, -0.002), ratio=1.0, min_peak=2.0)
CHECKS = ALL_TIERS + ("coherence", "coherence_hf", "offset")  # alongside the tiers, not part of the tier ladder
DURATION_TOL = 1.0
ALPHA = 0.05


def sanity(raw, x, fs, stim_len):
    """Durations, per-type median channel std after a 1 Hz high-pass, flat and NaN channel counts."""
    types = np.array(raw.get_channel_types())
    std = bandpass(np.nan_to_num(x), (1.0, 0.45 * fs), fs).std(-1)
    med = {t: float(np.median(std[types == t])) for t in np.unique(types)}
    return dict(
        neural_s=raw.n_times / raw.info["sfreq"], stim_s=stim_len / fs,
        median_std=med,
        n_flat=int(np.sum(std < 1e-3 * np.median(std))), n_nan=int(np.isnan(x).any(-1).sum()),
    )


def sanity_flags(trial):
    """Human-readable problems found by sanity()."""
    flags = []
    if abs(trial["neural_s"] - trial["stim_s"]) > DURATION_TOL:
        flags.append(f"duration differs by {trial['neural_s'] - trial['stim_s']:+.2f} s")
    for t, v in trial["median_std"].items():
        lo, hi = UNIT_RANGES.get(t, (0, np.inf))
        if not lo <= v <= hi:
            flags.append(f"{t} median std {v:.3g} outside [{lo:g}, {hi:g}]")
    if trial["n_flat"] or trial["n_nan"]:
        flags.append(f"{trial['n_flat']} flat, {trial['n_nan']} NaN channels")
    return flags


def _lag_samples(lags, fs):
    return np.arange(round(lags[0] * fs), round(lags[1] * fs) + 1)


def _valid(lags_s, valid):
    return (lags_s >= valid[0] - 1e-9) & (lags_s <= valid[1] + 1e-9)


def low_tier(neural, stims, names, fs, rng):
    """Cross-validated 0.5-8 Hz forward model for one subject: scores, nulls, TRF, per-trial offsets and drift."""
    lags = _lag_samples(LOW["lags"], fs)
    m = round(LOW["min_shift"] * fs)
    others = [[j for j, n in enumerate(names) if n != name] for name in names]
    n_mm = LOW["n_mismatch"] if all(others) else 0
    # short trials (< 2 * min_shift, e.g. 10 s peaky speech) shift by at least a quarter of the trial instead
    shifts = [np.concatenate([[0], rng.integers(min(m, len(s) // 4), len(s) - min(m, len(s) // 4), LOW["n_circ"])])
              for s in stims]
    mism = [[np.resize(stims[j], len(s)) for j in rng.choice(o, n_mm)] if n_mm else [] for s, o in zip(stims, others)]
    ac = [autocorr(s, len(lags)) for s in stims]
    xc = [xcorr(x, s, lags, k) for x, s, k in zip(neural, stims, shifts)]  # (1 + n_circ, C, L) per trial
    ac_mm = [[autocorr(s, len(lags)) for s in ms] for ms in mism]
    xc_mm = [[xcorr(x, s, lags, [0])[0] for s in ms] for x, ms in zip(neural, mism)]

    n_var = 1 + LOW["n_circ"] + n_mm
    scores = np.zeros((len(neural), n_var))
    offsets = np.zeros((len(neural), 3))  # whole trial, first half, second half (samples)
    sums = [(x.sum(-1), (x ** 2).sum(-1)) for x in neural]
    for idx in np.array_split(np.arange(len(neural)), min(LOW["n_folds"], len(neural))):
        train = np.setdiff1d(np.arange(len(neural)), idx)
        W = forward_trf(sum(ac[i] for i in train), sum(xc[i] for i in train), LOW["alpha"])
        W_mm = [forward_trf(sum(ac_mm[i][v] for i in train), sum(xc_mm[i][v] for i in train), LOW["alpha"])
                for v in range(n_mm)]
        for i in idx:
            # held-out r of every variant from the test trial's statistics (models.score), without predictions
            x, n = neural[i], neural[i].shape[1]
            r = score(W, xc[i], ac[i], stims[i].sum(), *sums[i], n)  # true and circular shifts (np.roll keeps ac)
            r_mm = [score(w, g, a, s.sum(), *sums[i], n) for w, g, a, s in zip(W_mm, xc_mm[i], ac_mm[i], mism[i])]
            scores[i] = np.concatenate([r, np.reshape(r_mm, (n_mm, r.shape[1]))]).mean(-1)
            pred = convolve(stims[i], W[0], lags, n)
            h, rng_ = n // 2, round(LOW["offset_range"] * fs)
            offsets[i] = [peak_shift(x, pred, rng_), peak_shift(x[:, :h], pred[:, :h], rng_),
                          peak_shift(x[:, h:], pred[:, h:], rng_)]

    mean = scores.mean(0)
    null_c, null_m = mean[1:1 + LOW["n_circ"]], mean[1 + LOW["n_circ"]:]
    half_s = np.array([x.shape[1] / 2 / fs for x in neural])
    keep = _valid(lags / fs, LOW["valid"])
    trf = forward_trf(sum(ac), sum(xc), LOW["alpha"])[..., keep]  # all trials: true + circular nulls
    gfp = np.sqrt((trf ** 2).mean(1))
    return trf[0], dict(
        r=float(mean[0]), r_trials=scores[:, 0].tolist(), null_circ=null_c.tolist(), null_mismatch=null_m.tolist(),
        p_circ=p_value(mean[0], null_c), p_mismatch=p_value(mean[0], null_m) if n_mm else None,
        lags_s=(lags[keep] / fs).tolist(), gfp=gfp[0].tolist(),
        null_gfp_50=np.median(gfp[1:], 0).tolist(), null_gfp_95=np.percentile(gfp[1:], 95, 0).tolist(),
        peak_s=float(lags[keep][np.argmax(gfp[0])] / fs),
        trial_offsets_s=_none_for_nan(offsets[:, 0] / fs),
        drift_ppm=_none_for_nan((offsets[:, 2] - offsets[:, 1]) / fs / half_s * 1e6),
    )


def segments(x, s, name, fs, cfg=LOW):
    """
    A single trial cut into up to cfg n_folds contiguous segments of at least cfg min_segment s (lists of neural
    arrays, stimuli and names), so its low tier can be cross-validated; unchanged if too short for two.
    """
    n = min(cfg["n_folds"], int(x.shape[-1] / (cfg["min_segment"] * fs)))
    if n < 2:
        return [x], [s], [name]
    edges = np.linspace(0, x.shape[-1], n + 1).astype(int)
    return ([x[:, a:b] for a, b in zip(edges[:-1], edges[1:])], [s[a:b] for a, b in zip(edges[:-1], edges[1:])],
            [name] * n)


def _none_for_nan(x):
    """List with NaN replaced by None (valid JSON)."""
    return [None if np.isnan(v) else float(v) for v in x]


def snr(trf, lags_s, window, noise):
    """RMS over channels and the latency window, relative to the RMS over the negative-lag noise window."""
    w = (lags_s >= window[0]) & (lags_s <= window[1])
    n = (lags_s >= noise[0]) & (lags_s <= noise[1])
    return np.sqrt((trf[..., w] ** 2).mean((-1, -2))) / np.sqrt((trf[..., n] ** 2).mean((-1, -2)))


def _accumulate_trf(acc, raw, feature, cfg=None):
    """
    Add one trial's statistics for the 1-15 Hz 'trf' offset TRF (offset.TRF): neural data at cfg fs (or the native
    rate if lower, down to cfg min_fs) band-passed and z-scored, regressor offset.whiten() of the envelope
    feature(fs) at that rate.
    """
    cfg = offset_mod.TRF if cfg is None else cfg
    x, fs = resampled(raw, cfg["fs"])
    if fs < cfg["min_fs"] or acc["fs"] not in (None, fs):  # too slow for 1-15 Hz, or mixed rates: not estimated
        acc["fs"] = -1
        return
    s = feature(fs)
    n = min(x.shape[1], len(s))
    xb = zscore(bandpass(x[:, :n], cfg["band"], fs), axis=-1)
    sb = offset_mod.whiten(s[:n], cfg["band"], fs, cfg["regressor"])
    lags = _lag_samples(cfg["lags"], fs)
    acc["acorr"] = acc["acorr"] + autocorr(sb, len(lags))
    acc["xcorr"] = acc["xcorr"] + xcorr(xb, sb, lags, [0])[0]
    acc["fs"] = fs
    acc["pos"] = _positions(raw)


def _positions(raw):
    """{channel name: xyz} of a Raw (zeros / NaN where unknown; canonical_map drops those)."""
    return {c["ch_name"]: np.asarray(c["loc"][:3], float) for c in raw.info["chs"]}


def _subject_seed(seed, subject):
    """Integer seed of a subject: seed + its id (as before), or + a checksum of a non-integer id."""
    if isinstance(subject, (int, np.integer)):
        return seed + int(subject)
    return seed + zlib.crc32(str(subject).encode())


def _subject_bads(records):
    """Union of the bads of a subject's trials (headers only), the fallback for bads that cannot be interpolated."""
    bads = set()
    for record in records:
        try:
            bads.update(record.neural_data_fn().info["bads"])
        except Exception:  # noqa: BLE001 - the trial fails (and is reported) when it is loaded
            pass
    return sorted(bads)


def validate_subject(records, picks, reference, cache, seed, tiers=CHECKS, save_trfs=False, coh_cfg=COH,
                     coh_hf_cfg=COH_HF):
    """
    Run sanity checks and the requested tiers (and coherence) on one subject's trials.

    Nulls come from independent streams per check, spawned from seed. With save_trfs, the true TRFs (channels x
    lags) and the pooled coherency (frequencies x channels) are returned under 'arrays' (see report.save).
    """
    # spawn(4)[:3] equals spawn(3): adding the hf-coherence stream left the other checks' nulls unchanged
    rng_low, rng_hf, rng_coh, rng_coh_hf = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4))
    neural, stims, names, trials, coh, coh_hf = [], [], [], [], [], []
    # 'trf' offset montage pre-check: from the sidecars before any data are read (default format), else on the
    # first trial's channels; an offset-only run (--update-offset) of an unmappable montage stops there
    trf_error = None
    if "offset" in tiers:
        montage = sidecar_montage(records[0], picks)
        trf_error = None if montage is None else offset_mod.montage_error(*montage)
    offset_only = set(tiers) <= {"offset"}
    if trf_error and offset_only:
        return dict(subject=records[0].subject, trials=[], modality="eeg", offset_trf=dict(error=trf_error))
    subject_bads = _subject_bads(records)
    hf = {tier: dict(acorr=0, xcorr=0) for tier in TIERS}
    trf_acc = dict(acorr=0, xcorr=0, fs=None, pos=None)  # 1-15 Hz TRF for the 'trf' offset (EEG)
    fs_hf, fs_low, modality, channels = None, None, "eeg", None
    for record in records:
        info = dict(subject=record.subject, session=record.session, trial=record.trial)
        trials.append(info)
        try:
            stim = pick_stimulus(record)
            if stim is None:
                info["error"] = "no speech audio or envelope stimulus"
                continue
            raw = load_neural(record, picks, reference, subject_bads=subject_bads)
            modality = "meg" if {"mag", "grad"} & set(raw.get_channel_types()) else "eeg"
            if channels not in (None, raw.ch_names):
                raise ValueError("channels differ from this subject's earlier trials")
            channels = raw.ch_names

            x, fs = resampled(raw, LOW["fs"])
            if fs_low not in (None, fs):
                raise ValueError(f"low-tier rate {fs} Hz differs from this subject's earlier trials ({fs_low} Hz)")
            s = stimulus_feature(stim, "low", fs, cache)
            info.update(sanity(raw, x, fs, len(s)), stimulus=stim.name)
            info["flags"] = sanity_flags(info)
            n = min(x.shape[1], len(s))
            neural.append(zscore(bandpass(x, LOW["band"], fs)[:, :n], axis=-1))
            stims.append(zscore(bandpass(s, LOW["band"], fs)[:n]))
            names.append(stim.name)
            fs_low = fs  # == LOW["fs"] unless the native rate is lower (never upsampled)
            info["low_index"] = len(neural) - 1

            if "offset" in tiers and modality == "eeg" and trf_error is None:
                if trf_acc["pos"] is None:
                    trf_error = offset_mod.montage_error(channels, _positions(raw))
                    if trf_error and offset_only:
                        info["skipped"] = "offset-only run stopped: " + trf_error  # later trials not listed
                        break
                if trf_error is None:
                    _accumulate_trf(trf_acc, raw, lambda fs: stimulus_feature(stim, "low", fs, cache))

            if "coherence" in tiers:
                x, fs = resampled(raw, coh_cfg["fs"])
                c = trial_coherency(stimulus_feature(stim, "low", fs, cache), x, fs, rng_coh, coh_cfg)
                if c is not None:
                    if coh and len(c["freqs"]) != len(coh[0]["freqs"]):
                        raise ValueError("coherence frequencies differ from this subject's earlier trials")
                    coh.append(c)

            if "coherence_hf" in tiers and raw.info["sfreq"] >= coh_hf_cfg["fs"]:
                x, fs = resampled(raw, coh_hf_cfg["fs"])
                s = stimulus_feature(stim, "hf", fs, cache)
                c = None if s is None else trial_coherency(s, x, fs, rng_coh_hf, coh_hf_cfg)
                if c is not None:
                    if coh_hf and len(c["freqs"]) != len(coh_hf[0]["freqs"]):
                        raise ValueError("hf coherence frequencies differ from this subject's earlier trials")
                    coh_hf.append(c)

            if not set(TIERS) & set(tiers) or raw.info["sfreq"] < HF["min_fs"]:
                continue
            x, fs_hf = resampled(raw, HF["fs"])
            s = stimulus_feature(stim, "hf", fs_hf, cache)
            if s is None:
                continue
            n = min(x.shape[1], len(s))
            lags = _lag_samples(HF["lags"], fs_hf)
            m = round(HF["min_shift"] * fs_hf)
            shifts = np.concatenate([[0], rng_hf.integers(m, n - m, HF["n_null"])])
            for tier, cfg in TIERS.items():
                if tier not in tiers:
                    continue
                sb = zscore(bandpass(s[:n], cfg["band"], fs_hf))
                hf[tier]["acorr"] = hf[tier]["acorr"] + autocorr(sb, len(lags))
                xb = bandpass(x[:, :n], cfg["band"], fs_hf)
                hf[tier]["xcorr"] = hf[tier]["xcorr"] + xcorr(xb, sb, lags, shifts)
        except NoGoodChannels as e:  # e.g. every ear channel bad: nothing to validate, not a failure
            info["skipped"] = f"skipped: {e}"
        except Exception as e:
            info["error"] = f"{type(e).__name__}: {e}"
            info["traceback"] = traceback.format_exc(limit=3)

    out = dict(subject=records[0].subject, trials=trials, modality=modality)
    arrays = dict(channels=np.array(channels or []))
    n_segments = 0
    if "low" in tiers and len(neural) == 1:
        neural, stims, names = segments(neural[0], stims[0], names[0], fs_low)
        n_segments = len(neural) if len(neural) > 1 else 0
    if "low" in tiers and len(neural) >= 2:
        arrays["low"], out["low"] = low_tier(neural, stims, names, fs_low, rng_low)
        out["low"]["n_segments"] = n_segments  # > 0: one trial cut into segments for cross-validation
        arrays["low_lags_s"] = np.array(out["low"]["lags_s"])
        out["_low_trf"] = dict(channels=channels, trf=arrays["low"])  # for the grand-average butterfly
        for i, t in enumerate(trials):
            if "low_index" in t:
                t["r"] = out["low"]["r_trials"][t["low_index"]]
                t["offset_s"] = out["low"]["trial_offsets_s"][t["low_index"]]
    if trf_error and modality == "eeg":
        out["offset_trf"] = dict(error=trf_error)
    elif np.ndim(trf_acc["xcorr"]) and (trf_acc["fs"] or -1) > 0:
        cfg = offset_mod.TRF
        lags = _lag_samples(cfg["lags"], trf_acc["fs"])
        w = forward_trf(trf_acc["acorr"], trf_acc["xcorr"], cfg["alpha"])
        rec = offset_mod.trf_record(w, lags / trf_acc["fs"], channels, trf_acc["pos"], cfg)
        out["offset_trf"] = rec if rec is not None else dict(error=offset_mod.montage_error(channels, trf_acc["pos"]))
    if fs_hf is not None:
        lags_s = _lag_samples(HF["lags"], fs_hf) / fs_hf
        keep = _valid(lags_s, HF["valid"])
        lags_s = lags_s[keep]
        out["fs_hf"] = fs_hf
        for tier, cfg in TIERS.items():
            if not np.ndim(hf[tier]["xcorr"]):
                continue
            # (1 + nulls, ch, lags), trimmed to the lags unaffected by the edges of the fitted lag window
            trf = forward_trf(hf[tier]["acorr"], hf[tier]["xcorr"], HF["alpha"])[..., keep]
            ratio = snr(trf, lags_s, cfg["window"][modality], HF["noise"])
            gfp = np.sqrt((trf ** 2).mean(1))
            env = np.sqrt((np.abs(hilbert(trf, axis=-1)) ** 2).mean(1))  # Hilbert-envelope GFP (offset estimate)
            out[tier] = dict(
                snr=float(ratio[0]), null_snr=ratio[1:].tolist(), p=p_value(ratio[0], ratio[1:]),
                lags_s=lags_s.tolist(), gfp=gfp[0].tolist(), null_gfp_50=np.median(gfp[1:], 0).tolist(),
                null_gfp_95=np.percentile(gfp[1:], 95, 0).tolist(),
                env=env[0].tolist(), null_env_50=np.median(env[1:], 0).tolist(),
            )
            arrays[tier], arrays[f"{tier}_lags_s"] = trf[0], lags_s
    for key, trials_c, cfg in (("coherence", coh, coh_cfg), ("coherence_hf", coh_hf, coh_hf_cfg)):
        if not trials_c:
            continue
        c, null = pool_trials(trials_c)
        freqs = trials_c[0]["freqs"]
        out[key] = dict(n_trials=len(trials_c), **rejection_summary(trials_c), freqs=freqs.tolist(),
                        **spectrum_stats(c, null, freqs, cfg["band"]))
        arrays[key], arrays[f"{key}_freqs"] = c, freqs
        out[f"_{key}"] = dict(channels=channels, freqs=freqs, coh=c, null=null)  # for pooling over subjects
    if save_trfs:
        out["arrays"] = arrays
    n_err = sum("error" in t for t in trials)
    skips = [t["skipped"] for t in trials if "skipped" in t]
    r = out.get("low", {}).get("r", np.nan)
    skipped = f", {len(skips)} {skips[0]}" if skips else ""  # e.g. "3 skipped: all 12 channels ... are bad"
    print(f"subject {out['subject']}: {len(trials)} trials ({n_err} failed{skipped}), r={r:.3f}",
          flush=True)
    return out


def group_summary(subjects, tiers=ALL_TIERS, coh_cfg=COH, coh_hf_cfg=COH_HF):
    """Population statistics and pass/fail per tier."""
    summary = {}
    low = [s["low"] for s in subjects if "low" in s]
    if len({len(s["lags_s"]) for s in low}) > 1:
        raise ValueError("subjects were validated at different low-tier rates (native rates below 64 Hz differ)")
    if low:
        r = np.array([s["r"] for s in low])
        null_c = np.array([s["null_circ"] for s in low]).mean(0)
        mm = [s["null_mismatch"] for s in low]
        null_m = np.array(mm).mean(0) if all(mm) else None
        gfp = np.mean([np.array(s["gfp"]) / np.array(s["null_gfp_50"]) for s in low], 0)
        # jitter: spread of trial offsets around each subject's median; drift: per-trial half-to-half change
        # offsets at the search edge are None (no peak within LOW offset_range) and are left out
        offs = [np.array(s["trial_offsets_s"], dtype=float) for s in low]
        rel = np.concatenate([o - np.nanmedian(o) for o in offs if np.isfinite(o).any()] or [np.array([])])
        rel = rel[np.isfinite(rel)]
        drift = np.array([d for s in low for d in s["drift_ppm"] if d is not None])
        summary["low"] = dict(
            n_subjects=len(low), mean_r=float(r.mean()), median_r=float(np.median(r)),
            p_circ=p_value(r.mean(), null_c), p_mismatch=p_value(r.mean(), null_m) if null_m is not None else None,
            frac_subjects_sig=float(np.mean([s["p_circ"] < ALPHA for s in low])),
            trf_peak_s=float(low[0]["lags_s"][np.argmax(gfp)]),
            jitter_sd_ms=float(1e3 * rel.std()), jitter_mad_ms=float(1e3 * 1.4826 * np.median(np.abs(rel))),
            n_offsets_at_edge=int(sum((~np.isfinite(o)).sum() for o in offs)),
            drift_ppm_median=float(np.median(drift)),
            drift_ppm_se=float(1.2533 * drift.std() / np.sqrt(len(drift))),
        )
        summary["low"]["pass"] = bool(
            summary["low"]["p_circ"] < ALPHA and (null_m is None or summary["low"]["p_mismatch"] < ALPHA))
    summary.update(tier_summaries(subjects))
    for key, cfg in (("coherence", coh_cfg), ("coherence_hf", coh_hf_cfg)):
        coh = [s[key] for s in subjects if key in s]
        if not coh or len({len(s["freqs"]) for s in coh}) != 1:
            continue
        true = np.mean([s["band_coh"] for s in coh])
        null = np.array([s["null_band"] for s in coh]).mean(0)
        summary[key] = dict(
            n_subjects=len(coh), band=list(cfg["band"]), mean_band_coh=float(true),
            null_band_50=float(np.median(null)), p_band=p_value(true, null),
            frac_subjects_sig=float(np.mean([s["p_band"] < ALPHA for s in coh])),
            reject_neural=cfg["reject_neural"], reject_stim=cfg["reject_stim"],
            mean_frac_rejected=float(np.mean([s["frac_rejected"] for s in coh])),
            max_frac_rejected=float(np.max([s["frac_rejected"] for s in coh])),
        )
        summary[key]["pass"] = bool(summary[key]["p_band"] < ALPHA)
    summary["offset"] = offset_mod.offsets(subjects)
    summary["drift"] = offset_mod.drift(subjects)
    summary["validation_tier"] = ladder(summary, tiers)
    summary["tiers_run"] = list(tiers)
    return summary


def ladder(summary, tiers=ALL_TIERS):
    """
    Highest tier passed: tiers are cumulative (a higher tier only counts if every lower one that was run passed), and
    a tier flagged as a stimulus artefact does not count.
    """
    tier = "none"
    for t in (t for t in ALL_TIERS if t in tiers):
        if not summary.get(t, {}).get("pass") or summary.get(t, {}).get("artefact"):
            break
        tier = t
    return tier


def artefact_ratio(res, window, zero=ARTEFACT["window"], pre=ARTEFACT["pre"]):
    """
    Peaks of the subject-mean TRF GFP (relative to each subject's median null GFP): within zero (s) around 0 ms
    divided by the peak in the latency window (> 1: the response at 0 ms dominates), the peak at 0 ms, and the peak
    before the stimulus (pre).
    """
    lags = np.array(max((s["lags_s"] for s in res), key=len))
    rel = np.mean([np.interp(lags, s["lags_s"], np.array(s["gfp"]) / np.array(s["null_gfp_50"])) for s in res], 0)
    sel = [(lags >= a - 1e-9) & (lags <= b + 1e-9) for a, b in (zero, window, pre)]
    if not all(m.any() for m in sel):
        return np.nan, np.nan, np.nan
    z, w, b = (float(rel[m].max()) for m in sel)
    return z / w, z, b


def tier_summaries(subjects):
    """
    Population statistics of the mlr / brainstem tiers: subjects whose high-frequency rate is below HF min_fs are
    left out (nominal at those rates), a NaN SNR never passes, and a tier whose response at 0 ms (stimulus pickup,
    implant artefact) dominates its latency window is flagged as an artefact (ARTEFACT).
    """
    out = {}
    for tier, cfg in TIERS.items():
        subs = [s for s in subjects if tier in s and s.get("fs_hf", HF["min_fs"]) >= HF["min_fs"]]
        res = [s[tier] for s in subs]
        if not res:
            continue
        true = np.mean([s["snr"] for s in res])
        null = np.array([s["null_snr"] for s in res]).mean(0)
        out[tier] = dict(
            n_subjects=len(res), mean_snr=float(true), p=p_value(true, null),
            frac_subjects_sig=float(np.mean([s["p"] < ALPHA for s in res])),
        )
        out[tier]["pass"] = bool(np.isfinite(true) and out[tier]["p"] < ALPHA)
        ratio, peak0, pre = artefact_ratio(res, cfg["window"][subs[0].get("modality", "eeg")])
        f = lambda x: float(x) if np.isfinite(x) else None  # noqa: E731 (valid JSON)
        out[tier].update(zero_ms_ratio=f(ratio), zero_ms_peak=f(peak0), pre_stimulus_peak=f(pre), artefact=bool(
            tier == "brainstem" and ((np.isfinite(ratio) and ratio >= ARTEFACT["ratio"]
                                      and peak0 >= ARTEFACT["min_peak"])
                                     or (np.isfinite(pre) and pre >= ARTEFACT["min_peak"]))))
    return out


def retier(result):
    """
    Recompute the mlr / brainstem summaries and the tier of an existing result with the current rules (min_fs, NaN,
    artefact) from its per-subject statistics; the earlier labels are kept under summary['pre_retier'].
    """
    summary = result["summary"]
    tiers = summary.get("tiers_run") or result["config"].get("tiers") or ALL_TIERS
    old = {k: summary.get(k) for k in ("validation_tier", *TIERS)}
    for tier in TIERS:
        summary.pop(tier, None)
    summary.update(tier_summaries(result["subjects"]))
    summary["validation_tier"] = ladder(summary, tiers)
    summary.setdefault("pre_retier", old)
    summary["retiered"] = dict(rules="HF min_fs, NaN SNR fails, 0-ms artefact check", HF_min_fs=HF["min_fs"],
                               ARTEFACT=ARTEFACT, commit=_commit())
    return result


class PooledCoherence:
    """
    Coherence spectra over subjects, accumulated from each subject's pooled coherency as results arrive: the mean of
    the per-subject channel-mean |coherency| ('mean'), and |complex mean over subjects| averaged over the channels
    all subjects have ('pooled'), each against the same statistic of the nulls draw by draw, with per-frequency
    p-values. Mixed frequency grids (native rates below COH fs that differ) are not pooled.
    """

    def __init__(self, band=COH["band"], key="coherence"):
        self.band, self.key = band, key
        self.n, self.freqs, self.mixed = 0, None, False
        self.mean, self.null = 0, 0
        self.channels = defaultdict(lambda: [0, 0, 0])  # name: [sum of coherency, sum of null coherency, count]

    def add(self, result):
        c = result.pop(f"_{self.key}", None)
        if c is None or self.mixed:
            return
        if self.freqs is not None and len(c["freqs"]) != len(self.freqs):
            self.mixed = True
            return
        self.n, self.freqs = self.n + 1, c["freqs"]
        self.mean = self.mean + np.nanmean(np.abs(c["coh"]), -1)
        self.null = self.null + np.nanmean(np.abs(c["null"]), -1)
        for i, ch in enumerate(c["channels"]):
            acc = self.channels[ch]
            acc[0], acc[1], acc[2] = acc[0] + c["coh"][:, i], acc[1] + c["null"][..., i], acc[2] + 1

    def result(self):
        if not self.n or self.mixed:
            return None
        common = [v for v in self.channels.values() if v[2] == self.n]
        out = dict(freqs=self.freqs.tolist(), n_subjects=self.n, n_common_channels=len(common))
        stats = [("mean", self.mean / self.n, self.null / self.n)]
        if common:
            stats.append(("pooled", np.nanmean([np.abs(v[0] / self.n) for v in common], 0),
                          np.nanmean([np.abs(v[1] / self.n) for v in common], 0)))
        b = (self.freqs >= self.band[0]) & (self.freqs <= self.band[1])
        for key, true, null in stats:
            out[key] = dict(
                coh=true.tolist(), null_50=np.median(null, 0).tolist(), null_95=np.percentile(null, 95, 0).tolist(),
                p=[p_value(v, d) for v, d in zip(true, null.T)], band_coh=float(true[b].mean()),
                p_band=p_value(true[b].mean(), null[:, b].mean(1)),
            )
        return out


def _commit():
    """Git commit of the validator code (with '+dirty' for local changes), or None outside a checkout."""
    import subprocess
    root = __import__("os").path.dirname(__file__)
    try:
        rev = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "--", "."], capture_output=True,
                               text=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return None


class PooledTRF:
    """Grand-average 0.5-8 Hz TRF (channels x lags) over subjects, on the channels every subject has."""

    def __init__(self):
        self.n, self.lags, self.mixed = 0, None, False
        self.channels = defaultdict(lambda: [0, 0])  # name: [sum of TRFs, count]

    def add(self, result):
        t = result.pop("_low_trf", None)
        if t is None or self.mixed:
            return
        lags = result["low"]["lags_s"]
        if self.lags is not None and len(lags) != len(self.lags):
            self.mixed = True
            return
        self.n, self.lags = self.n + 1, lags
        for ch, w in zip(t["channels"], t["trf"]):
            acc = self.channels[ch]
            acc[0], acc[1] = acc[0] + w, acc[1] + 1

    def result(self):
        common = {ch: v[0] / self.n for ch, v in self.channels.items() if v[1] == self.n}
        if not self.n or self.mixed or not common:
            return None
        return dict(n_subjects=self.n, lags_s=list(self.lags), channels=list(common),
                    trf=np.round(np.array(list(common.values())), 6).tolist())


def validate(subjects, picks="data", reference=None, n_jobs=4, seed=0, tiers=CHECKS, save_trfs=False, coh=None):
    """
    Validate a dataset. subjects maps subject id to its TrialRecords (see load.group_by_subject).

    picks are passed to raw.pick() (e.g. 'eeg', 'meg'); reference ('average', channel names or None) is applied to
    the picked data before any check. tiers selects which of CHECKS to run (sanity checks always run). With
    save_trfs, each subject's TRFs and coherency are kept under 'arrays' (written to an npz by report.save). coh
    overrides entries of COH, e.g. dict(reject_neural=None, reject_stim=None) to switch outlier-window rejection off.
    Returns per-subject results and the population summary.
    """
    if not subjects:  # varano2022 (2026-11-28): an empty standardisation was "validated" (and its raw then pruned)
        raise ValueError("no trials to validate (empty standardised directory or selection)")
    coh_cfg = {**COH, **(coh or {})}
    coh_hf_cfg = {**COH_HF, **{k: v for k, v in (coh or {}).items() if k.startswith("reject_") and k != "reject_band"}}
    pooled = {"coherence": PooledCoherence(coh_cfg["band"]), "coherence_hf": PooledCoherence(coh_hf_cfg["band"],
                                                                                              "coherence_hf")}
    cache, grand, results = {}, PooledTRF(), []
    with ThreadPoolExecutor(n_jobs) as pool:
        for res in pool.map(
                lambda kv: validate_subject(kv[1], picks, reference, cache, _subject_seed(seed, kv[0]), tiers,
                                            save_trfs, coh_cfg, coh_hf_cfg), subjects.items()):
            for p in pooled.values():
                p.add(res)  # drops the subject's null coherency once accumulated
            grand.add(res)
            results.append(res)
    config = dict(LOW=LOW, HF=HF, TIERS=TIERS, COH=coh_cfg, COH_HF=coh_hf_cfg, UNIT_RANGES=UNIT_RANGES,
                  interpolate_bads=INTERPOLATE_BADS, commit=_commit(), picks=picks,
                  reference=reference, seed=seed, tiers=list(tiers), OFFSET=offset_mod.OFFSET,
                  OFFSET_TRF=offset_mod.TRF, OFFSET_TRUST=offset_mod.TRUST)
    summary = group_summary(results, tiers, coh_cfg, coh_hf_cfg)
    for key, p in pooled.items():
        if key in summary and p.result() is not None:
            summary[key]["spectrum"] = p.result()
    if "low" in summary and grand.result() is not None:
        summary["low"]["grand_trf"] = grand.result()
    return dict(config=config, summary=summary, subjects=results)
