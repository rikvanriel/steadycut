"""Pixel horizon-lock corrective layer for subject-track serving.

Why this exists: the absolute-aim slot composition levels the horizon
from gyro attitude (q_w) and a coverage-window gravity up. On real
footage the stitched sphere's content sits a few degrees off that
prediction (a common-mode sphere-vs-q_w offset, both lenses), and at
excursion slot pitch (pitch_b ~ -45 deg) the projection of that offset
into the delivered frame amplifies by ~1/u_y (u_y ~ 0.27): a ~5 deg
sphere offset delivers a >20 deg bank while level slots (u_y ~ 0.8)
deliver almost nothing. No constant rotation fixes it -- the offset
rotates with span/attitude -- so the correction is measured from the
pixels of the render window itself.

Method (per render window, serving path only):
  * Tap sparse pre-stage-two sphere frames (every STRIDE_FRAMES-th
    baked lens frame) through the SAME sphere assembly the render
    uses -- same size, tone stills and trim mask -- so the tapped
    pixels are the rendered sphere pixels. (An earlier tap omitted
    tone and ran at half size for cost; on the excursion window its
    poles disagreed with the full-graph poles by up to 13 deg and it
    found no fit at the excursion peak frames at all. The estimator's
    luminance preselect is population-sensitive exactly where two
    segment families compete, so tap fidelity is not optional.)
  * Fit sphere-up per tapped frame with the dark-vertical pole-plane
    estimator: LSD segments near the local meridian, dark median
    luminance (tree/tower verticals against bright snow/sky), each
    segment's endpoint rays define a plane through the origin that
    the true up must lie in; a seeded RANSAC over segment-pole pairs
    plus IRLS plane refinement finds the up pole. Segments crossing
    a stitch seam are excluded (their pixels are a blend of lenses).
  * Gate each fit (candidate count, inlier fraction, plane residual,
    angle to the slot-predicted up, and a sphere-angle deadband:
    fits within FIT_PRED_DEADBAND_DEG of prediction correct by
    exactly zero -- that offset is inside gyro sourcing tolerance.
    Fits more than MAX_FIT_PRED_DEG from prediction are plane flips
    and rejected.
  * Turn gated fits into correction rotvecs (predicted-up -> fitted-up,
    minimal rotation, sphere/body frame), median+lowpass smooth the
    rotvec series IN THE SPHERE FRAME, clamp magnitude and rate, and
    only then project per frame through each frame's slot geometry
    (subject_coords.apply_horizon_correction) -- the 1/u_y swing
    happens at projection, never in the smoothed series, and the
    projection caps the delivered tilt change so the swing cannot
    amplify a few sphere degrees into a >20 deg bank.

Degrade-safe by construction: too few gated fits, a failed tap, or a
missing cv2 all yield NO correction and the render that comes out is
the uncorrected render, bit for bit. There is no held-over state
between renders. Opt out with env STEADYCUT_NO_HORIZON_LOCK (any
value other than "0") or by not requesting the layer (render kwarg).

Gate thresholds are justified by the estimator's measured behaviour
on real sphere frames: per-frame pole residual medians 2-6 deg,
bootstrap sigma 0.5-1.1 deg, inlier fractions typically 0.65-0.83,
candidate counts in the dozens, and occasional plane flips tens of
degrees off. The gates sit at the edges of those distributions, not
inside them.
"""

from __future__ import annotations

import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Tap geometry: the serving sphere size (2048x1024); frames every 10th.
TAP_SIZE = (2048, 1024)
STRIDE_FRAMES = 10

# Per-fit gates (see module docstring for the measured spreads).
MIN_CANDIDATES = 20
MIN_INLIER_FRAC = 0.5
MAX_RESID_MED_DEG = 6.0
MAX_FIT_PRED_DEG = 10.0  # plane flips land 27-46 deg off; real fits <7

# Sphere-angle deadband (deg from the gyro-predicted up): a fit this
# close to prediction carries no actionable correction. Measured on
# a real excursion window, fitted-vs-predicted sphere angles sit at
# ~5 deg at EVERY anchor, level and excursion alike (range 1.6-7.4
# over the window; median 4.8), and the gyro sourcing agreement
# itself has p50 2.5 / p95 5.5 deg -- so below ~6 deg the offset is
# indistinguishable from sourcing tolerance, while projecting it at
# excursion pitch (u_y ~ 0.27) amplifies it past 20 deg delivered.
# Samples at or below the deadband contribute an exact-zero
# correction node instead of a rotvec; the delivered-tilt cap in
# apply_horizon_correction bounds whatever passes above it.
FIT_PRED_DEADBAND_DEG = 6.0

# Correction series shaping.
MIN_GATED_FITS = 3  # fewer gated fits in a window -> no correction
MEDIAN_WIN = 5      # fits (~0.83 s at 60 fps stride 10)
MOVAVG_WIN = 3
MAX_CORR_DEG = 8.0
MAX_CORR_RATE_DEG_S = 3.0  # measured span swings move ~0.5-2 deg/s

_LSD_MIN_LEN_2048 = 25.0  # banked estimator length floor at 2048 wide
_SEAM_BAND_2048 = 14.0


@dataclass(frozen=True)
class SphereUpFit:
    """One gated-quality sphere-up estimate from a tapped frame."""

    n: np.ndarray          # unit up pole in sphere/body coords
    n_candidates: int      # dark-vertical segments that reached the fit
    inlier_frac: float     # pole pairs... segments with residual < 6 deg
    resid_med_deg: float   # median plane residual over inliers


def _dirs_at(xs, ys, w, h):
    """Pixel -> unit direction(s), mirrored-azimuth convention.

    The stitched sphere's azimuth increases opposite to pixel x under
    ffmpeg v360, so directions use az = -(x/w)*2pi (dx -> -dx versus
    the analytic sphere_maps convention). This is the convention the
    estimator was validated under against production sphere frames;
    the identity convention reads 17-27 deg residuals instead of 4-6.
    Returns (dirs (...,3), az, el).
    """
    az = -(xs / w) * 2.0 * np.pi
    el = (0.5 - ys / h) * np.pi
    ce = np.cos(el)
    return (np.stack([ce * np.sin(az), np.sin(el), ce * np.cos(az)],
                     axis=-1), az, el)


def _segment_poles(gray, pred=None):
    """Segment plane poles (unit, sign-free) surviving the preselect.

    The preselection half of fit_sphere_up, split out so temporal
    pooling can gather poles from neighbouring tap frames and fit
    once (see fit_pole_from_poles). Returns an (nc, 3) array or
    None when too few usable segments survive (whiteout,
    featureless snow, blank frames -- the degrade path starts
    here). `pred` semantics are fit_sphere_up's.
    """
    import cv2

    gray = np.asarray(gray)
    if gray.ndim != 2 or gray.size == 0:
        return None
    h, w = gray.shape
    scale = w / 2048.0
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    out = lsd.detect(gray)[0]
    if out is None or len(out) == 0:
        return None
    seg = out[:, 0, :] if out.ndim == 3 else out
    seg = seg.astype(float)
    length = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    seg = seg[length >= _LSD_MIN_LEN_2048 * scale]
    if len(seg) < MIN_CANDIDATES:
        return None

    # Median luminance along each segment (dark preselect: tree/tower
    # verticals read ~50-110 where snow/track edges read ~200-230; an
    # unfiltered fit locks onto the snow-track segment population).
    t_samp = np.linspace(0.15, 0.85, 7)
    xs_s = seg[:, 0:1] + (seg[:, 2:3] - seg[:, 0:1]) * t_samp[None, :]
    ys_s = seg[:, 1:2] + (seg[:, 3:4] - seg[:, 1:2]) * t_samp[None, :]
    xi = np.clip(np.round(xs_s).astype(int), 0, w - 1)
    yi = np.clip(np.round(ys_s).astype(int), 0, h - 1)
    lum_med = np.median(gray[yi, xi], axis=1)

    d1, _, _ = _dirs_at(seg[:, 0], seg[:, 1], w, h)
    d2, _, _ = _dirs_at(seg[:, 2], seg[:, 3], w, h)
    mx = 0.5 * (seg[:, 0] + seg[:, 2])
    my = 0.5 * (seg[:, 1] + seg[:, 3])
    dm, azm, elm = _dirs_at(mx, my, w, h)
    chord = d2 - d1
    chord = chord / np.maximum(
        np.linalg.norm(chord, axis=1, keepdims=True), 1e-300)
    if pred is not None:
        # Meridian tangent toward the predicted pole at the midpoint:
        # the great-circle direction from the midpoint toward `pred`.
        pred_u = np.asarray(pred, float)
        pred_u = pred_u / max(np.linalg.norm(pred_u), 1e-300)
        dm_u = dm / np.maximum(
            np.linalg.norm(dm, axis=1, keepdims=True), 1e-300)
        tang = pred_u[None, :] - dm_u * (dm_u @ pred_u)[:, None]
        tang_n = np.linalg.norm(tang, axis=1)
        tang = tang / np.maximum(tang_n[:, None], 1e-300)
    else:
        pred_u = None
        tang_n = np.ones(len(seg))
        # Analytic meridian tangent at the segment midpoint (+Y pole).
        tang = np.stack([-np.sin(elm) * np.sin(azm), np.cos(elm),
                         -np.sin(elm) * np.cos(azm)], axis=-1)
    cos_vert = np.abs(np.einsum("ij,ij->i", chord, tang))

    # Seam exclusion: segments crossing a stitch seam (w/4, 3w/4) or
    # touching the wrap edge carry blended-lens pixels.
    band = _SEAM_BAND_2048 * scale
    seam_bad = (np.minimum(seg[:, 0], seg[:, 2]) < band) | \
        (np.maximum(seg[:, 0], seg[:, 2]) > w - band)
    for sx in (w / 4.0, 3.0 * w / 4.0):
        straddle = ((seg[:, 0] - sx) * (seg[:, 2] - sx) < 0)
        near = (np.abs(seg[:, 0] - sx) < band) | \
            (np.abs(seg[:, 2] - sx) < band)
        seam_bad |= straddle | near

    keep = (cos_vert > 0.94) & (lum_med < 160) & \
        (np.abs(np.degrees(elm)) <= 60.0) & (~seam_bad) & (tang_n > 1e-6)
    d1, d2 = d1[keep], d2[keep]
    if len(d1) < MIN_CANDIDATES:
        return None

    # Segment poles: the plane through the origin and the segment's
    # two endpoint rays contains the vertical line, so up . pole = 0.
    poles = np.cross(d1, d2)
    pn = np.linalg.norm(poles, axis=1)
    poles = poles[pn > 1e-12]
    if len(poles) < MIN_CANDIDATES:
        return None
    poles = poles / np.linalg.norm(poles, axis=1, keepdims=True)
    nc = len(poles)

    return poles


def fit_pole_from_poles(poles, pred=None, seed=20261213):
    """Pole-plane fit (RANSAC + IRLS) over segment poles.

    The fitting half of fit_sphere_up, split out for temporal
    pooling: `poles` may mix frames (already expressed in the
    centre frame -- see measure_and_correct). Candidate poles are
    kept within 70 deg of `pred` (or sphere +Y), the same family
    preselect as the single-frame fit. Returns a SphereUpFit or
    None. Deterministic for a fixed seed.
    """
    poles = np.asarray(poles, float)
    if len(poles) < MIN_CANDIDATES:
        return None
    nc = len(poles)
    if pred is not None:
        pred_u = np.asarray(pred, float)
        pred_u = pred_u / max(np.linalg.norm(pred_u), 1e-300)
    else:
        pred_u = None

    rng = np.random.default_rng(seed)

    pairs = rng.integers(0, nc, size=(8000, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    cand = np.cross(poles[pairs[:, 0]], poles[pairs[:, 1]])
    cn = np.linalg.norm(cand, axis=1)
    cand = cand[cn > 1e-9]
    cand = cand / cn[cn > 1e-9][:, None]
    if pred_u is not None:
        cand = cand[np.abs(cand @ pred_u) > np.cos(np.radians(70.0))]
    else:
        cand = cand[np.abs(cand[:, 1]) > np.cos(np.radians(70.0))]
    if len(cand) == 0:
        return None
    resid = np.degrees(np.arcsin(np.clip(
        np.abs(poles @ cand.T), 0.0, 1.0)))
    n = cand[int(np.argmax((resid < 6.0).sum(axis=0)))].copy()

    # IRLS plane refinement at tightening thresholds: smallest
    # eigenvector of the inlier pole gram matrix (sign-free).
    for thr in (6.0, 4.0, 3.0):
        for _ in range(8):
            r = np.degrees(np.arcsin(np.clip(np.abs(poles @ n), 0, 1)))
            m = r < thr
            if m.sum() < 8:
                break
            _, _, vt = np.linalg.svd(poles[m], full_matrices=False)
            n_new = vt[-1]
            moved = np.degrees(np.arccos(np.clip(abs(n_new @ n), -1, 1)))
            n = n_new
            if moved < 1e-6:
                break
    if (n @ pred_u < 0) if pred_u is not None else (n[1] < 0):
        n = -n
    r = np.degrees(np.arcsin(np.clip(np.abs(poles @ n), 0, 1)))
    inl = r < 6.0
    return SphereUpFit(
        n=n / max(np.linalg.norm(n), 1e-300),
        n_candidates=int(nc),
        inlier_frac=float(inl.mean()) if nc else 0.0,
        resid_med_deg=float(np.median(r[inl])) if inl.any() else 99.0)




def fit_sphere_up(gray, pred=None, seed=20261213):
    """Dark-vertical pole-plane sphere-up fit on one equirect frame.

    `gray` is a 2-D luminance array (the tap emits format=gray).
    `pred` is the gyro-predicted up unit vector in the same sphere
    coords, when known: the near-meridian preselect is then referenced
    to the meridian through `pred`, not to sphere +Y. That matters at
    excursion attitude, where the predicted up sits ~33 deg from +Y:
    a +Y-referenced preselect rejects most true verticals there and
    the surviving subset biases the pole back toward +Y (measured as
    span-mean rotvec compression: excursion x -2.6 vs -4.7 deg,
    levelB z +0.6 vs -4.2 deg on a representative 15 s excursion window). With pred
    referenced preselect the same frames give excursion (-4.1, 1.4,
    -0.1) deg. Returns a SphereUpFit, or None when too few usable
    segments survive preselection. Deterministic: the RANSAC pairs
    come from a fixed-seed generator, so the same frame always fits
    the same pole.
    """
    poles = _segment_poles(gray, pred=pred)
    if poles is None:
        return None
    return fit_pole_from_poles(poles, pred=pred, seed=seed)


def minimal_rotvec_deg(a, b):
    """Minimal rotation (deg rotvec) taking unit a to unit b."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a / max(np.linalg.norm(a), 1e-300)
    b = b / max(np.linalg.norm(b), 1e-300)
    axis = np.cross(a, b)
    s = np.linalg.norm(axis)
    c = float(np.clip(a @ b, -1.0, 1.0))
    if s < 1e-12:
        return np.zeros(3)
    return axis / s * np.degrees(np.arctan2(s, c))


def angle_between_deg(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(
        (a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-300),
        -1.0, 1.0))))


def _median_filter(x, win):
    n = len(x)
    win = min(win, n if n % 2 == 1 else n - 1)
    if win <= 1 or n == 0:
        return x.copy()
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    xp = np.pad(x, ((pad_l, pad_r), (0, 0)), mode="edge")
    return np.stack([np.median(xp[i:i + win], axis=0) for i in range(n)])


def _movavg_filter(x, win):
    n = len(x)
    win = min(win, n)
    if win <= 1 or n == 0:
        return x.copy()
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    xp = np.pad(x, ((pad_l, pad_r), (0, 0)), mode="edge")
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), xp]), axis=0)
    return (c[win:] - c[:-win]) / win


def _clamp_norms(x, max_norm):
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    return x * np.minimum(1.0, max_norm / np.maximum(nrm, 1e-300))


def _rate_limit(t, x, max_rate_deg_s, fixed=None):
    """Forward+backward passes so every adjacent step obeys the cap.

    `fixed` marks nodes that must not move (the exact-zero deadband
    nodes): a violating step into a fixed node pulls the free
    neighbour toward it instead of moving the fixed node. Pulling a
    neighbour can disturb its other step, so passes repeat until
    every step obeys the cap, bounded by the node count; the loop
    exits after the first feasible pass.
    """
    x = x.copy()
    t = np.asarray(t, float)
    fixed = (np.zeros(len(x), bool) if fixed is None
             else np.asarray(fixed, bool))
    for _ in range(len(x) + 1):
        for i in range(1, len(x)):
            dt = float(t[i] - t[i - 1])
            if dt <= 0:
                continue
            d = x[i] - x[i - 1]
            nrm = np.linalg.norm(d)
            cap = max_rate_deg_s * dt
            if nrm > cap:
                if not fixed[i]:
                    x[i] = x[i - 1] + d * (cap / nrm)
                elif not fixed[i - 1]:
                    x[i - 1] = x[i] - d * (cap / nrm)
        for i in range(len(x) - 2, -1, -1):
            dt = float(t[i + 1] - t[i])
            if dt <= 0:
                continue
            d = x[i] - x[i + 1]
            nrm = np.linalg.norm(d)
            cap = max_rate_deg_s * dt
            if nrm > cap:
                if not fixed[i]:
                    x[i] = x[i + 1] + d * (cap / nrm)
                elif not fixed[i + 1]:
                    x[i + 1] = x[i] - d * (cap / nrm)
        if len(x) < 2:
            break
        dts = np.diff(t)
        steps = np.linalg.norm(np.diff(x, axis=0), axis=1)
        if np.all(steps[dts > 0]
                  <= max_rate_deg_s * dts[dts > 0] + 1e-9):
            break
    return x


def smooth_correction(times, rotvecs_deg):
    """Median + lowpass + clamp + rate-cap a rotvec series (sphere frame).

    Order matters and is the hardened gate set: median rejects single
    flipped fits, the moving average lowpasses, the magnitude clamp
    bounds the correction at MAX_CORR_DEG, and the rate cap bounds
    how fast the sphere-frame correction itself may move. Nothing
    here sees delivered tilt -- the 1/u_y amplification is applied
    later, per frame, at projection.
    """
    t = np.asarray(times, float)
    x = np.asarray(rotvecs_deg, float)
    if len(x) == 0:
        return x.copy()
    x = _median_filter(x, MEDIAN_WIN)
    x = _movavg_filter(x, MOVAVG_WIN)
    x = _clamp_norms(x, MAX_CORR_DEG)
    x = _rate_limit(t, x, MAX_CORR_RATE_DEG_S)
    return x


def build_correction(sample_times, fits, preds):
    """Gate fits against predictions; return ((times, rotvecs), stats).

    `fits` holds SphereUpFit-or-None per sample, `preds` the matching
    slot-predicted up unit vectors. Returns None (zero correction)
    when fewer than MIN_GATED_FITS survive every gate -- the degrade
    choice is zero, never a held-over correction from elsewhere.

    Deadband: a quality-gated fit whose sphere angle to prediction
    is at or below FIT_PRED_DEADBAND_DEG is inside gyro sourcing
    tolerance, so it enters the returned series as an exact-zero
    rotvec node (the correction there is zero, and interpolation
    ramps to it) rather than entering the smoothing. The smoothing
    and its magnitude/rate shaping run on the above-deadband fits
    only, exactly as before.

    The rate cap then runs again on the ordered merged series. The
    smoothing cap bounds steps within the above-deadband
    subsequence only, so a gated node next to an exact-zero deadband
    node could otherwise step by its full magnitude in one stride.
    Deadband nodes stay exact zero; their free neighbours ramp
    toward them within the cap, in both directions.
    """
    rejects = Counter()
    kept_t, kept_rv, kept_ang = [], [], []
    zero_t = []
    for t, fit, pred in zip(sample_times, fits, preds):
        if fit is None:
            rejects["no_fit"] += 1
            continue
        if fit.n_candidates < MIN_CANDIDATES:
            rejects["candidates"] += 1
            continue
        if fit.inlier_frac < MIN_INLIER_FRAC:
            rejects["inliers"] += 1
            continue
        if fit.resid_med_deg > MAX_RESID_MED_DEG:
            rejects["residual"] += 1
            continue
        ang = angle_between_deg(fit.n, pred)
        if ang > MAX_FIT_PRED_DEG:
            rejects["flip"] += 1
            continue
        if ang <= FIT_PRED_DEADBAND_DEG:
            zero_t.append(float(t))
            kept_ang.append(ang)
            continue
        kept_t.append(float(t))
        kept_rv.append(minimal_rotvec_deg(pred, fit.n))
        kept_ang.append(ang)
    stats = {
        "n_samples": int(len(list(sample_times))),
        "n_gated": int(len(kept_t)),
        "n_deadband": int(len(zero_t)),
        "n_rejected": int(sum(rejects.values())),
        "rejects": dict(rejects),
    }
    if len(kept_t) < MIN_GATED_FITS:
        stats["applied"] = False
        stats["reason"] = ("fewer than %d gated fits above the %.1f deg "
                           "deadband" % (MIN_GATED_FITS,
                                         FIT_PRED_DEADBAND_DEG))
        return None, stats
    sm = smooth_correction(np.array(kept_t), np.array(kept_rv))
    all_t = np.array(kept_t + zero_t, float)
    all_rv = np.vstack([sm, np.zeros((len(zero_t), 3))])
    is_deadband = np.array([False] * len(kept_t) + [True] * len(zero_t))
    order = np.argsort(all_t, kind="stable")
    merged_t, merged_rv = all_t[order], all_rv[order]
    merged_rv = _rate_limit(merged_t, merged_rv, MAX_CORR_RATE_DEG_S,
                            fixed=is_deadband[order])
    # Record magnitudes are the applied (post-cap) gated values.
    mags = np.linalg.norm(merged_rv[~is_deadband[order]], axis=1)
    stats.update({
        "applied": True,
        "max_corr_deg": round(float(mags.max()), 3),
        "median_corr_deg": round(float(np.median(mags)), 3),
        "fit_pred_median_deg": round(float(np.median(kept_ang)), 3),
        "fit_pred_deadband_deg": FIT_PRED_DEADBAND_DEG,
        "stride_frames": STRIDE_FRAMES,
        "tap_size": list(TAP_SIZE),
        "max_corr_clamp_deg": MAX_CORR_DEG,
        "corr_rate_cap_deg_s": MAX_CORR_RATE_DEG_S,
    })
    return (merged_t, merged_rv), stats


def tap_filtergraph(spec, gain, fps, stride=STRIDE_FRAMES,
                    size=TAP_SIZE, tone=None, mask_override=None):
    """Sphere tap graph: select-before-sphere on baked lens tracks.

    Selection sits on the lens inputs, so the expensive v360+merge
    runs only on tapped frames (measured bit-identical to a
    per-sample seek build; a seek-per-sample tap costs ~1.3 s per
    sample and is a serving non-starter). Tone stills and the trim
    mask ride along exactly as in the render graph: the estimator's
    dark preselect reads luminance, and tone shifts segment
    populations on the frames that matter most. Returns
    (graph, mask_path).
    """
    from steadycut.render.stitch import sphere_filtergraph

    sfg, mask = sphere_filtergraph(spec, gain, size, tone=tone,
                                   mask_override=mask_override)
    sel = ("select='not(mod(n,%d))',setpts=N/(%r)/TB"
           % (int(stride), float(fps)))
    fg = ("[0:v]%s[ha];[1:v]%s[hb];" % (sel, sel)
          + sfg.replace("[0:v]", "[ha]").replace("[1:v]", "[hb]"))
    # framesync in maskedmerge emits at the union of its inputs'
    # timestamps. The mask track carries millisecond-quantized pts
    # that never coincide with the lens-clock stamps, so each sphere
    # frame comes out twice, ~0.3 ms apart; the tap labels frames by
    # output count, so the pairs became duplicate samples at wrong
    # times. An fps stage at the source rate right after the merge
    # collapses each pair onto one dense grid slot.
    fg = fg.replace("format=yuv444p[s]",
                    "fps=%r,format=gray[s]" % float(fps))
    return fg, mask


def extract_tap_frames(lens_a, lens_b, spec, gain, fps, max_samples,
                       stride=STRIDE_FRAMES, size=TAP_SIZE, tone=None,
                       mask_override=None):
    """Run the tap; return (frame_index_of_first, iterator-of-gray-frames).

    Samples land in a temp rawvideo file (never a pipe: a long window
    would buffer the whole tap in memory). Reading is streaming, one
    frame at a time. Raises RuntimeError on ffmpeg failure -- the
    caller degrades to zero correction.
    """
    from steadycut.render.reframe import mask_input_args

    fg, mask = tap_filtergraph(spec, gain, fps, stride, size,
                               tone=tone, mask_override=mask_override)
    fps_str = ("%.6f" % float(fps)).rstrip("0").rstrip(".")
    fd, tmp_name = tempfile.mkstemp(suffix=".raw", prefix="horizon-tap-")
    args = ["ffmpeg", "-hide_banner", "-v", "error", "-y",
            "-i", str(lens_a), "-i", str(lens_b)]
    args += mask_input_args(mask, fps_str)
    for tp in tone or ():
        args += ["-loop", "1", "-framerate", fps_str, "-i", str(tp)]
    args += ["-filter_complex", fg, "-map", "[s]",
             "-frames:v", str(int(max_samples)),
             "-f", "rawvideo", tmp_name]
    try:
        subprocess.run(args, check=True, capture_output=True, text=True)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    w, h = size
    frame_bytes = w * h

    def _frames():
        try:
            with open(tmp_name, "rb") as fh:
                while True:
                    buf = fh.read(frame_bytes)
                    if len(buf) < frame_bytes:
                        break
                    yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w)
        finally:
            Path(tmp_name).unlink(missing_ok=True)

    return _frames()


def measure_and_correct(path, lens_a, lens_b, spec, gain, fps, duration,
                        pred_up=None, tone=None, mask_override=None,
                        coverage=None):
    """Measure the correction for one render window; return (record, path).

    `path` is the delivery-slot ControlPoint list (travel fold and
    snap re-reference already applied by the caller, times in
    delivery seconds). `coverage` is the interval (first, last) on
    that same clock inside which the correction may act (the
    absolute-aim coverage): without it the lock stays OFF -- the
    serving path must never correct frames no aim covered, and
    measure_and_correct degrades before any tap runs. On any
    degrade -- no coverage, no gated correction, tap failure
    handled by the caller -- returns the ORIGINAL path object
    unchanged. On success returns a dense per-frame path on exactly
    build_command_file's frame grid with corrected rolls (zero
    correction outside coverage, tapered at its edges and past the
    last gated fit by apply_horizon_correction), so the per-frame
    projection (not knot interpolation) is what delivers.
    """
    from steadycut.framing.subject_coords import apply_horizon_correction
    from steadycut.render.reframe import (ControlPoint, interp_angle_deg)

    knots = sorted((p for p in path if p.t >= 0.0), key=lambda p: p.t)
    if not knots:
        return {"applied": False, "reason": "no path point at/after t=0"}, path
    if coverage is None:
        return {"applied": False,
                "reason": "no coverage supplied: lock off"}, path
    if pred_up is None:
        # No gyro-predicted up series: the slot triples alone do not
        # determine it (levelling fixes delivered tilt only), so
        # there is nothing honest to measure against. Degrade.
        return {"applied": False,
                "reason": "no predicted-up series supplied"}, path
    pred_t_arr = np.asarray(pred_up[0], float)
    pred_d_arr = np.asarray(pred_up[1], float)
    fps_f = float(fps)
    last_t = float(knots[-1].t)
    n_frames = int(np.ceil(last_t * fps_f)) + 1
    if duration is not None:
        n_frames = min(n_frames, int(np.ceil(float(duration) * fps_f)) + 1)
    max_samples = n_frames // STRIDE_FRAMES + 2

    kt = np.array([p.t for p in knots])
    kvals = {name: np.array([getattr(p, name) for p in knots], float)
             for name in ("yaw", "pitch", "roll")}

    times, fits, preds = [], [], []
    frames = extract_tap_frames(lens_a, lens_b, spec, gain, fps_f,
                                max_samples, tone=tone,
                                mask_override=mask_override)
    for j, gray in enumerate(frames):
        k = j * STRIDE_FRAMES
        t = k / fps_f
        if t > last_t + 1.0 / fps_f:
            break
        n_pred = np.array([np.interp(t, pred_t_arr, pred_d_arr[:, k])
                           for k in range(3)])
        n_pred = n_pred / max(np.linalg.norm(n_pred), 1e-300)
        times.append(t)
        preds.append(n_pred)
        fits.append(fit_sphere_up(gray, pred=n_pred))
    correction, stats = build_correction(times, fits, preds)
    record: dict = {"applied": False}
    record.update(stats)
    if correction is None:
        return record, path
    corr_t, corr_rv = correction

    grid = np.arange(0.0, last_t + 1e-9, 1.0 / fps_f)
    dense = [ControlPoint(
        t=float(tt),
        yaw=float(y), pitch=float(p), roll=float(r),
        fov=float(fv))
        for tt, y, p, r, fv in zip(
            grid,
            interp_angle_deg(grid, kt, kvals["yaw"]),
            interp_angle_deg(grid, kt, kvals["pitch"]),
            interp_angle_deg(grid, kt, kvals["roll"]),
            np.interp(grid, kt, [p.fov for p in knots]))]
    corrected = apply_horizon_correction(dense, corr_t, corr_rv,
                                           pred_t_arr, pred_d_arr,
                                           coverage=coverage)
    record["applied"] = True
    record["coverage_s"] = [float(coverage[0]), float(coverage[1])]
    return record, corrected
