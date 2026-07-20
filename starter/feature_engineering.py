"""Causal feature engineering for end-of-turn (EOT) pause classification.

Every feature computed here comes from audio strictly before the pause being
scored (audio[0:pause_start]) plus metadata about earlier, already-resolved
pauses in the same turn (prior_pauses). Nothing about the current pause's
own duration/outcome, or about audio after it, may leak in.

Group C also includes trailing_unvoiced_frames/_ratio: how much of the
WINDOW_S lookback is unvoiced right up to the pause. last_voiced_run_len==0
alone can't tell "voice already faded to silence" (typical of a true eot)
apart from "a brief unvoiced sound mid-word" (which can happen in a hold
too) -- these two add that context.
"""
import numpy as np

from features import speech_before, frame_energy_db, f0_contour, HOP_MS

WINDOW_S = 1.5      # lookback window for the "shape before the pause" groups
TAIL_S = 0.3        # "final ~300ms" window used by the slope-at-the-end features

# Rough, NOT tuned, cross-gender/language speech ballparks. These exist only
# to stabilize turn-relative normalization (median_f0_full, median_e_full,
# mean_run) when little turn history exists yet -- see _confidence_weight
# and its use in extract_features. Revisit if worth tuning per-language.
GLOBAL_F0_FALLBACK_HZ = 150.0       # rough cross-gender/language F0 middle-ground
GLOBAL_ENERGY_FALLBACK_DB = -30.0   # rough mid-level speech energy
GLOBAL_RUN_LEN_FALLBACK = 5.0       # rough typical voiced-run length, in frames


def _linear_slope(times, values):
    """OLS slope of values vs. times; 0.0 if fewer than 2 points."""
    if len(values) < 2:
        return 0.0
    return float(np.polyfit(times, values, 1)[0])


def _frame_times(n_frames, hop_ms=HOP_MS):
    """Start time (s) of each frame, given a common hop size."""
    return np.arange(n_frames, dtype=np.float64) * (hop_ms / 1000.0)


def _voiced_runs(f0):
    """Contiguous voiced (F0 > 0) run lengths, plus the length of the
    trailing run (0 if the sequence ends on an unvoiced/empty frame)."""
    voiced = f0 > 0
    runs = []
    run_len = 0
    for v in voiced:
        if v:
            run_len += 1
        else:
            if run_len > 0:
                runs.append(run_len)
            run_len = 0
    trailing = run_len
    if run_len > 0:
        runs.append(run_len)
    return runs, trailing


def _confidence_weight(time_so_far, full_ramp_s=5.0):
    """0.0 at time_so_far=0, ramping linearly to 1.0 by full_ramp_s seconds
    of turn history, capped at 1.0 after. Error analysis (per RUNLOG) found
    pauses early in a turn -- with little time_so_far to normalize
    turn-relative stats against -- disproportionately represented among our
    worst prediction errors; this weight blends those stats toward a fixed
    global fallback until enough turn history has accumulated."""
    return float(min(1.0, time_so_far / full_ramp_s))


def extract_features(x, sr, pause_start, prior_pauses):
    """Causal feature vector + parallel names for the pause at pause_start.

    x, sr: full audio array and sample rate for this turn's WAV.
    pause_start: seconds, the pause being scored.
    prior_pauses: list of {"pause_start", "pause_end"} dicts for earlier
        pauses in the SAME turn only (all with pause_end <= pause_start).
    """
    # CRITICAL: truncate immediately. Nothing below may touch audio past this.
    x = x[:int(pause_start * sr)]
    for pp in prior_pauses:
        assert pp["pause_end"] <= pause_start, (
            f"prior pause {pp} extends past current pause_start={pause_start}"
        )

    # how much to trust turn-relative normalization stats vs. the global
    # fallback constants above -- see _confidence_weight.
    confidence_w = _confidence_weight(pause_start)

    names = []
    feats = []

    min_samples = sr // 10  # 100ms floor, same guard train.py's skeleton uses

    # ---- whole-turn-so-far context, reused by several groups below ----
    if len(x) >= min_samples:
        f0_full = f0_contour(x, sr)
        e_full = frame_energy_db(x, sr)
    else:
        f0_full = np.zeros(0, dtype=np.float32)
        e_full = np.zeros(0, dtype=np.float32)
    voiced_full = f0_full[f0_full > 0]
    median_f0_full = float(np.median(voiced_full)) if len(voiced_full) > 0 else 0.0
    median_e_full = float(np.median(e_full)) if len(e_full) > 0 else 0.0

    # ---- last WINDOW_S seconds before the pause ----
    seg = speech_before(x, sr, pause_start, window_s=WINDOW_S)
    if len(seg) >= min_samples:
        f0 = f0_contour(seg, sr)
        e = frame_energy_db(seg, sr)
    else:
        f0 = np.zeros(0, dtype=np.float32)
        e = np.zeros(0, dtype=np.float32)

    voiced_mask = f0 > 0
    voiced = f0[voiced_mask]
    f0_times = _frame_times(len(f0))
    voiced_times = f0_times[voiced_mask]
    e_times = _frame_times(len(e))

    # ==================== A. pitch shape ====================
    f0_slope = _linear_slope(voiced_times, voiced)

    if len(voiced_times) > 0:
        tail_mask = voiced_times >= (voiced_times[-1] - TAIL_S)
        f0_slope_last_300ms = _linear_slope(voiced_times[tail_mask], voiced[tail_mask])
    else:
        f0_slope_last_300ms = 0.0

    # blend toward GLOBAL_F0_FALLBACK_HZ when there isn't much turn-so-far
    # history to trust median_f0_full yet (early-turn instability, see
    # _confidence_weight); f0_range_norm below deliberately keeps using the
    # raw median_f0_full, unblended.
    effective_median_f0 = (confidence_w * median_f0_full
                            + (1 - confidence_w) * GLOBAL_F0_FALLBACK_HZ)
    f0_final_minus_median = float(voiced[-1]) - effective_median_f0 if len(voiced) > 0 else 0.0

    if len(voiced) > 0 and median_f0_full > 0:
        f0_range_norm = float(voiced.max() - voiced.min()) / median_f0_full
    else:
        f0_range_norm = 0.0

    voiced_frac = float(len(voiced)) / len(f0) if len(f0) > 0 else 0.0

    names += ["f0_slope", "f0_slope_last_300ms", "f0_final_minus_median",
              "f0_range_norm", "voiced_frac"]
    feats += [f0_slope, f0_slope_last_300ms, f0_final_minus_median,
              f0_range_norm, voiced_frac]

    # ==================== B. energy dynamics ====================
    energy_slope = _linear_slope(e_times, e)

    if len(e_times) > 0:
        tail_mask_e = e_times >= (e_times[-1] - TAIL_S)
        energy_slope_last_300ms = _linear_slope(e_times[tail_mask_e], e[tail_mask_e])
    else:
        energy_slope_last_300ms = 0.0

    # blend toward GLOBAL_ENERGY_FALLBACK_DB when there isn't much turn-so-far
    # history to trust median_e_full yet (early-turn instability, see
    # _confidence_weight).
    effective_median_e = (confidence_w * median_e_full
                           + (1 - confidence_w) * GLOBAL_ENERGY_FALLBACK_DB)
    if len(e) > 0:
        tail_n = min(5, len(e))
        energy_final_minus_median = float(e[-tail_n:].mean()) - effective_median_e
    else:
        energy_final_minus_median = 0.0

    energy_std = float(np.std(e)) if len(e) > 0 else 0.0

    names += ["energy_slope", "energy_slope_last_300ms",
              "energy_final_minus_median", "energy_std"]
    feats += [energy_slope, energy_slope_last_300ms,
              energy_final_minus_median, energy_std]

    # ==================== C. final-segment lengthening ====================
    runs_full, trailing_full = _voiced_runs(f0_full)
    last_voiced_run_len = float(trailing_full)
    # runs_full's last element IS the trailing run only when the turn
    # currently ends on a voiced frame (trailing_full > 0) -- exclude it so
    # the ratio isn't comparing the trailing run against a mean that
    # includes itself. When trailing_full == 0 there's no trailing run to
    # drop, so runs_full is used as-is.
    prior_runs = runs_full[:-1] if trailing_full > 0 else runs_full
    # blend toward GLOBAL_RUN_LEN_FALLBACK when there isn't much turn-so-far
    # history to trust the prior-runs mean yet (early-turn instability, see
    # _confidence_weight) -- including the len(prior_runs) == 0 case, where
    # there is no turn-relative signal at all (turn_relative_mean_run = 0.0)
    # and the ratio should lean on the global fallback instead of a bare 1.0.
    turn_relative_mean_run = float(np.mean(prior_runs)) if len(prior_runs) > 0 else 0.0
    effective_mean_run = (confidence_w * turn_relative_mean_run
                           + (1 - confidence_w) * GLOBAL_RUN_LEN_FALLBACK)
    last_voiced_run_ratio = (last_voiced_run_len / effective_mean_run
                              if effective_mean_run > 0 else 1.0)

    names += ["last_voiced_run_len", "last_voiced_run_ratio"]
    feats += [last_voiced_run_len, last_voiced_run_ratio]

    # last_voiced_run_len == 0 alone can't tell "voice already faded out
    # before the pause" (typical of true eot) apart from "a brief unvoiced
    # sound mid-word" (can happen in a hold too) -- these two quantify how
    # much of the WINDOW_S lookback (seg/f0, not the whole turn) is unvoiced
    # trailing right up to the pause, which the former can't distinguish.
    if len(f0) > 0:
        reversed_voiced = (f0 > 0)[::-1]
        trailing_unvoiced_frames = float(
            len(f0) if not reversed_voiced.any() else np.argmax(reversed_voiced))
        trailing_unvoiced_ratio = trailing_unvoiced_frames / len(f0)
    else:
        trailing_unvoiced_frames = 0.0
        trailing_unvoiced_ratio = 0.0

    names += ["trailing_unvoiced_frames", "trailing_unvoiced_ratio"]
    feats += [trailing_unvoiced_frames, trailing_unvoiced_ratio]

    # ==================== D. turn context ====================
    pause_index = float(len(prior_pauses))
    time_so_far = float(pause_start)
    if len(prior_pauses) > 0:
        durs = [pp["pause_end"] - pp["pause_start"] for pp in prior_pauses]
        mean_prior_pause_dur = float(np.mean(durs))
        sum_prior_pause_dur = float(np.sum(durs))
    else:
        mean_prior_pause_dur = 0.0
        sum_prior_pause_dur = 0.0
    speech_ratio_so_far = (
        (time_so_far - sum_prior_pause_dur) / time_so_far if time_so_far > 0 else 0.0
    )

    names += ["pause_index", "time_so_far", "mean_prior_pause_dur",
              "speech_ratio_so_far"]
    feats += [pause_index, time_so_far, mean_prior_pause_dur, speech_ratio_so_far]

    return np.array(feats, dtype=np.float32), names
