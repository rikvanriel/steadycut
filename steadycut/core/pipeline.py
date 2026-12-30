"""Driving code: the pipeline owns intermediates, not /tmp files.

Every earlier investigation script passed numerics through .npy files and
temp videos by hand. This module is the single place that composition lives:
rendering, tracking, correlating and warping call each other with arrays and
small dataclasses. Videos are still files (they are large), but they travel
as explicit arguments and every numeric result is returned in memory.

Conventions shared here so tools agree:
- tracker plate scale is derived from the field of view, never hardcoded.
- smoothing is zero-phase (symmetric kernel, edge-padded): the acausal rule.
- framing is stated on every measurement (the far-field metric depends on it).
"""
from __future__ import annotations

import math
import subprocess
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

if TYPE_CHECKING:
    from steadycut.ingest.cameras.profiles import CameraProfile
    from steadycut.stabilization.path import StabPath


@dataclass(frozen=True)
class ClipSpec:
    """What to render: source file, window, framing. No correction in here.

    `profile` is the camera model's profile when known; every stage that needs
    a camera constant (axis map, lens geometry) reads it from here, so the X4
    is not baked into the stages themselves.

    `framing_pitch`'s default is a placeholder for tests and synthetic specs,
    NOT a production framing: the pitch is measured per recording by the
    framing policy for the mount (steadycut.framing.policies) and must never be
    carried across rides.

    `stitch` is input assembly (which lens pixels land where), not correction:
    it rides here so raw baselines and delivered clips render the same sphere
    and the delivered-vs-raw gate compares stabilization, not stitching.
    None inherits the StitchSpec default (blend, the working seam); callers
    that only measure (sync scan, pitch ladder, harness/calibration/
    framing instruments) or preview whole files (proxy) pass
    StitchSpec(method="legacy") explicitly at the call site, while
    delivered/human-viewed renders (main CLI, keyframe tiles, the
    path/reframe CLIs) deliberately follow the default.
    """
    source: str | Path
    source: str | Path
    start: float
    duration: float
    framing_pitch: float = -12.0
    fov: float = 120.0
    size: tuple[int, int] = (960, 720)
    profile: "CameraProfile | None" = None
    stitch: object = None


@dataclass(frozen=True)
class Traj:
    """Per-frame far-field motion: dx, dy (pixels at tracker scale), dtheta."""
    deltas: np.ndarray          # (N, 3) float
    inliers: np.ndarray         # (N,) int
    fps: float | None = None    # probed per source; never a camera constant


@dataclass(frozen=True)
class SyncResult:
    """Gyro-stamp offset measured on one file+window. See evaluate --sync-scan
    for the sign convention; confirm on a second window before using."""
    lag_ms: float
    r_best: float
    r_at_zero: float
    curve: tuple = ()
    inliers_med: float = 0.0
    # Significance floor for |r_best|, set by the estimator from the scan
    # length (4/sqrt(n)): a fixed 0.5 demands t~16 on a 26 s scan, so real
    # offsets read "weak" and get discarded. Default preserves old callers.
    r_thresh: float = 0.5


def plate_scale(h_fov: float, w: int = 1280, h: int = 960) -> tuple[float, float]:
    """Pixels per degree at tracker scale for a flat v360 output.

    v360 takes a horizontal fov and derives the vertical from the frame shape,
    so both scales derive from h_fov (validated: 10.67/9.15 at h_fov 120).
    """
    ppx = w / h_fov
    v_fov = 2.0 * math.degrees(math.atan(math.tan(math.radians(h_fov / 2)) * h / w))
    return ppx, h / v_fov


def gsmooth(x: np.ndarray, sigma_frames: float) -> np.ndarray:
    """Zero-phase Gaussian smoothing of a 1-D series (symmetric, edge-padded)."""
    r = max(1, int(3 * sigma_frames))
    k = np.arange(-r, r + 1)
    w = np.exp(-0.5 * (k / sigma_frames) ** 2)
    w /= w.sum()
    return np.convolve(np.pad(x, (r,), mode="edge"), w, mode="valid")[:len(x)]


def accumulate(traj: Traj) -> np.ndarray:
    """Per-frame positions, frame 0 at the origin: (N+1, 3)."""
    pos = np.zeros((len(traj.deltas) + 1, 3))
    pos[1:] = np.cumsum(traj.deltas, axis=0)
    return pos


def correlate(a: np.ndarray, b: np.ndarray,
              w: np.ndarray | None = None) -> float:
    """Finite-safe Pearson r; NaN where either side is missing or flat.

    With weights (per-interval inlier counts), a weighted Pearson: weak
    stretches stop voting instead of dragging the peak. w=None is exactly
    the old unweighted behaviour.
    """
    m = np.isfinite(a) * np.isfinite(b)
    if w is not None:
        m = m * np.isfinite(w) * (np.asarray(w) > 0)
    if m.sum() < 8:
        return float("nan")
    x, y = a[m], b[m]
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    if w is None:
        return float(np.corrcoef(x, y)[0, 1])
    wv = np.asarray(w[m], dtype=float)
    wv /= wv.sum()
    xm, ym = (wv * x).sum(), (wv * y).sum()
    cov = (wv * (x - xm) * (y - ym)).sum()
    var = (wv * (x - xm) ** 2).sum() * (wv * (y - ym) ** 2).sum()
    if var <= 0:
        return float("nan")
    return float(cov / np.sqrt(var))


def render_constant(spec: ClipSpec, dst: str | Path,
                   preset: str = "ultrafast", frames: int | None = None,
                   include_audio: bool = True,
                   dual_stream: bool | None = None,
                   travel_yaw: float | None = None) -> Path:
    """Render with a fixed framing pitch: the no-correction baseline."""
    from steadycut.render.reframe import ControlPoint, render as _render
    _render(spec.source, dst, [ControlPoint(t=0.0, fov=spec.fov,
                                            pitch=spec.framing_pitch)],
            start=spec.start, duration=spec.duration, size=spec.size,
            preset=preset,
            geometry=spec.profile.lens if spec.profile is not None else None,
            stitch=spec.stitch, frames=frames, include_audio=include_audio,
            dual_stream=dual_stream, travel_yaw=travel_yaw)
    return Path(dst)


def track_far(video: str | Path, stride: int = 1) -> Traj:
    """Far-field ORB+RANSAC trajectory of a rendered clip, in memory."""
    from steadycut.stabilization.far_track import track
    deltas, inl = track(str(video), stride=stride)
    return Traj(deltas=np.asarray(deltas, dtype=float),
                inliers=np.asarray(inl, dtype=int))


def gyro_pitch_per_frame(source: str | Path, t0: float, n: int,
                         fps: float | None = None,
                         axis_map=None, stride: int = 1) -> np.ndarray:
    """Mean gyro pitch (deg per frame) in each frame interval from t0.

    With stride > 1 the bins widen to cover stride frames each, matching a
    strided tracker: bin i covers [t0 + i*stride, t0 + (i+1)*stride) frames.
    stride=1 is exactly the old per-frame binning.

    The pitch column comes from the camera profile's axis map (X4 default).
    fps is probed from the source when not given -- deriving it from a module
    constant silently mis-bins 60 fps files.
    """
    from steadycut.ingest.telemetry import read_telemetry
    if fps is None:
        from steadycut.render.reframe import source_fps
        fps = source_fps(str(source))
    if axis_map is None:
        raise ValueError(
            "no measured axis map: pass the one the camera registry loaded "
            "for this body (registry.identify returns it); an unknown body is "
            "measured from its own footage on first use")
    col = axis_map.pitch[0]
    imu = read_telemetry(str(source))
    out = []
    for i in range(n):
        tc = t0 + (i * stride + stride / 2) / fps
        hw = stride / 2 / fps
        m = (imu.time_s >= tc - hw) * (imu.time_s < tc + hw)
        out.append(imu.gyro[m, col].mean() / fps if m.sum() else np.nan)
    return np.array(out)


def measure_sync(spec: ClipSpec, lags_ms=range(-200, 61, 10),
                 workdir: str | Path | None = None,
                 pad_s: float = 10.0, track_stride: int = 1) -> SyncResult:
    """Gyro-stamp offset for one file+window, returned -- not written.

    Renders a constant-framing baseline to a temp dir (kept only if workdir
    is given), tracks the far field, and correlates vertical image motion
    against gyro pitch across lags. Peak |r| wins; r at 0 is reported so a
    caller can tell unobservable from aligned.

    The scan runs on the clip padded by `pad_s` seconds each side (clamped
    at 0), not on the clip itself: on short windows the correlation strength
    is estimation noise -- one 6 s rock-garden window read r=-0.33 (weak,
    offset discarded) at fov 120 against r=-0.64 (strong, lag -100 ms) at
    fov 104.8, same lag both times -- while 20 s windows read strong at both
    fovs on all four validation windows. The lag applies to the clip; the
    padding only feeds the estimator.
    """
    from steadycut.ingest.telemetry import read_telemetry  # noqa: F401 (warms cache)
    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp())
    tmp.mkdir(parents=True, exist_ok=True)
    start = max(0.0, spec.start - pad_s)
    duration = spec.duration + spec.start - start + pad_s
    # The scan renders a constant-framing baseline and tracks FAR-FIELD motion
    # to correlate against gyro: sphere assembly is irrelevant to that, and
    # the blend bake (~1.4 s per second of window, measured) would be paid
    # on a 20 s+ padded scan it cannot see.
    # Force legacy here so sync measurement does not pay for stitching it
    # cannot see. (Delivered-vs-raw gates still render the spec's own stitch.)
    from steadycut.render.stitch import StitchSpec as _SS
    scan = replace(spec, start=start, duration=duration,
                   stitch=_SS(method="legacy"))
    video = tmp / "sync_raw.mp4"
    render_constant(scan, video)
    traj = track_far(video, stride=track_stride)
    _, ppdy = plate_scale(scan.fov)
    dy = traj.deltas[:, 1] / ppdy  # deg per frame
    curve = []
    axis_map = scan.profile.axis_map if scan.profile is not None else None
    for lag in lags_ms:
        pr = gyro_pitch_per_frame(scan.source, scan.start + lag / 1000.0,
                                  len(dy), axis_map=axis_map,
                                  stride=track_stride)
        curve.append((float(lag), correlate(pr, dy, w=traj.inliers)))
    best = max(curve, key=lambda kv: abs(kv[1]))
    r0 = dict(curve).get(0, float("nan"))
    return SyncResult(lag_ms=best[0], r_best=best[1], r_at_zero=r0,
                      curve=tuple(curve),
                      inliers_med=float(np.median(traj.inliers)),
                      r_thresh=4.0 / math.sqrt(len(dy)))



def correction_euler_axes(t, gyro, tau_s, axis_map=None, yaw_tau_s=None):
    """Pass yaw_tau_s to put yaw on its own leash (travel policies); None
    (default) is the legacy single-tau path, bit for bit."""

    """Yaw, pitch and roll for v360, in the order v360 actually composes them.

    v360 builds `R_yaw * R_pitch * R_roll` about Y, X and Z (vf_v360.c
    `calculate_rotation`, default `rotation_order` YAW/PITCH/ROLL), while
    `correction_axes` returns a rotation vector. Those three components in
    those three slots therefore build a DIFFERENT rotation from the one meant.

    The error scales with the correction, so it is negligible where the
    correction is small and dominant where it is not. Measured at corner 0.15:

        0519a  930s (rooty)      correction p95   9.6 deg -> Euler error p95  8.0
        0519a 1170s (rock garden) correction p95 47.3 deg -> Euler error p95 22.0

    A rider comparing clips on smooth trail saw no difference, which is
    consistent: there the correction is small. On a rock garden v360 is being
    asked for a rotation and rendering one 22 degrees away from it.

    Decomposing the DESIRED rotation in v360's order is exact, so this returns
    what the filter needs rather than an approximation of it. The axis-map signs
    are reused exactly as `correction_axes` applies them, so this changes the
    decomposition and nothing else.
    """
    from steadycut.stabilization import orientation as O
    qy, qp, qr = O.correction_axes(t, gyro, tau_s, axis_map,
                                    yaw_tau_s=yaw_tau_s)
    return _rotvec_to_v360(qp, qy, qr)


def _rotvec_to_v360(qp, qy, qr):
    """Signed body rotvec components -> v360 (yaw, pitch, roll) commands.

    Shared by the legacy and world paths: both produce signed rotvec
    components in correction_axes' body frame, and v360 needs the
    decomposition in the order it actually composes. One function so the
    two paths cannot diverge here (a world correction skipped this step
    once and toured the canopy with a frozen trend: 84 deg rotvec/Euler
    confusion at holder scale).
    """
    from steadycut.stabilization import orientation as O
    return _v360_from_quat(_corr_quat(qp, qy, qr))


def _corr_quat(qp, qy, qr):
    """Correction rotation quats from signed rotvec components.

    Components are (pitch, yaw, roll) in correction_axes' signed
    output convention, stacked as the (x, y, z) rotvec _rotvec_to_v360
    has always built. Splitting this out lets levelling compose
    against the rotation itself, before the single Euler encode.
    """
    from steadycut.stabilization import orientation as O
    corr = np.column_stack([qp, qy, qr])
    return O.from_rotvec(np.deg2rad(corr))


def _v360_from_quat(q):
    """Correction quats -> v360 (yaw, pitch, roll) commands.

    The encode half of _rotvec_to_v360, unchanged: `to_euler_zxy`
    inverts the renderer's MEASURED behavior, R_z(roll) R_x(pitch)
    R_y(-yaw): yaw negated, pitch and roll as given. Verified
    against real renders on fresh angles (0.8 px median vs 25+ px
    for every other sign/order combination) and against explicit
    matrices (round-trip 2.7e-6 deg). Single-axis probes cannot
    choose an order and must not be used to change one.
    """
    from steadycut.stabilization import orientation as O
    e = O.to_euler_zxy(q)
    return -e[:, 0], e[:, 1], e[:, 2]            # yaw, pitch, roll


def _apply_quat(q, v):
    """Rotate row vectors v by quats q (q * v * conj(q))."""
    from steadycut.stabilization import orientation as O
    qv = np.concatenate([np.zeros((len(v), 1)), np.asarray(v, float)],
                          axis=1)
    return O._mul(O._mul(q, qv), O._conj(q))[:, 1:]


def _view_tilts(v):
    """(pitch, roll) tilt angles (deg) of up vectors in view axes.

    Same convention as tilt_from_gravity on the integrated axes
    (pitch, yaw, roll): roll reads the pitch-axis component against
    the yaw (up) axis, pitch the roll-axis component against the
    horizontal magnitude. A level view has up == (0, 1, 0) here.
    """
    v = np.asarray(v, float)
    pitch = np.degrees(np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1])))
    roll = np.degrees(np.arctan2(-v[:, 0], v[:, 1]))
    return pitch, roll


def _level_slot_q(corr_q, t, up_body, valid, spans, roll_tau):
    """View-side levelled slot quats: slot = Lambda * C.

    up_body is the leveller's unsmoothed per-sample gravity up in
    integrated body axes, aligned by IMU index onto corr_q's
    samples; valid masks the unbridged frozen spans. The gravity
    up in the (unlevelled) view is conj(C) applied to up_body --
    the convention of the former post-thin replacement, whose
    pitch/roll shifts came from tilt_from_gravity of the body up
    (rendered upright) and so tracked the slow trend, not the
    fast correction. Its tilt
    angles are held/blended through frozen spans in that view
    frame (1 s pre-span median hold and 2 s raised-cosine rejoin
    for unbridged spans, a 2 s start-blend for bridged ones: the
    leveller's own constants), then smoothed with the per-sample
    roll_tau (pitch at LEVEL_TAU_S). Lambda is the conjugate of
    A, the shortest arc taking the smoothed view up to (0, 1, 0),
    composed on the view side, so the one rotation handed to the
    encode is _mul(Lambda, C). Equivalently Lambda is
    M^-1 * A * M with M the Ry(180) convention rotation
    diag(-1, 1, -1) fitted from renderer convention stills
    (residual < 1.1 deg): conjugation by M negates the arc's
    horizontal axis. Composing on the body side (C * Lambda)
    instead is a different rotation at any non-trivial C; it
    levels a still at fixed C, but its arc is transported by
    the varying C, so the modulated arc re-injects yaw/twist
    step into the delivered view (pinned by test).
    """
    from steadycut.stabilization import orientation as O
    from steadycut.stabilization.vqf_level import LEVEL_TAU_S
    t = np.asarray(t, float)
    n = len(t)
    up = np.asarray(up_body, float)
    ok = np.asarray(valid, bool) & np.all(np.isfinite(up), axis=1)
    v = np.full((n, 3), np.nan)
    if ok.any():
        vv = _apply_quat(O._conj(corr_q[ok]),
                         up[ok] / np.maximum(
                             np.linalg.norm(up[ok], axis=1,
                                            keepdims=True), 1e-12))
        v[ok] = vv / np.maximum(
            np.linalg.norm(vv, axis=1, keepdims=True), 1e-12)
    pitch_s, roll_s = _view_tilts(
        np.where(np.isfinite(v), v, 0.0))
    pitch_s = np.where(ok, pitch_s, np.nan)
    roll_s = np.where(ok, roll_s, np.nan)
    dt = float(np.median(np.diff(t))) if n > 1 else 1.0
    for a, b, bridged_span in spans:
        a, b = int(a), int(b)
        if bridged_span:
            m0 = min(a, int(round(2.0 / dt)), b + 1 - a)
            if m0 > 1 and a > 0 and np.isfinite(roll_s[a - 1]):
                wgt = 0.5 - 0.5 * np.cos(np.pi * np.arange(m0) / m0)
                roll_s[a:a + m0] = ((1 - wgt) * roll_s[a - 1]
                                    + wgt * roll_s[a:a + m0])
                pitch_s[a:a + m0] = ((1 - wgt) * pitch_s[a - 1]
                                     + wgt * pitch_s[a:a + m0])
            continue
        lo = max(0, a - int(round(1.0 / dt)))
        for arr in (pitch_s, roll_s):
            pre = arr[lo:a]
            pre = pre[np.isfinite(pre)]
            if len(pre):
                hold = float(np.median(pre))
            elif b + 1 < n and np.isfinite(arr[b + 1]):
                hold = float(arr[b + 1])
            elif np.isfinite(arr).any():
                hold = float(np.nanmedian(arr))
            else:
                hold = 0.0
            arr[a:b + 1] = hold
            m = min(n - b - 1, int(round(2.0 / dt)))
            if m > 1 and b + 1 < n and np.isfinite(arr[b + 1:b + 1 + m]).any():
                wgt = 0.5 - 0.5 * np.cos(np.pi * np.arange(m) / m)
                post = arr[b + 1:b + 1 + m].copy()
                arr[b + 1:b + 1 + m] = ((1 - wgt) * hold
                                        + wgt * post)
    # Samples with no usable up outside any span (alignment edges):
    # nearest finite tilt, else level.
    for arr in (pitch_s, roll_s):
        good = np.isfinite(arr)
        if not good.any():
            arr[:] = 0.0
        elif not good.all():
            idx = np.flatnonzero(good)
            arr[~good] = np.interp(np.flatnonzero(~good), idx,
                                   arr[good])
    pitch_s = O._smooth_1d(pitch_s, t, LEVEL_TAU_S)
    roll_s = O._smooth_1d(roll_s, t, roll_tau)
    pr, rr = np.radians(pitch_s), np.radians(roll_s)
    vs = np.column_stack([-np.sin(rr) * np.cos(pr),
                          np.cos(rr) * np.cos(pr), np.sin(pr)])
    # Shortest arc vs -> (0, 1, 0): quat (1 + vs_y, vs x target).
    # A is that arc; Lambda = conj(A) composes on the view side,
    # so the slot returned is Lambda * C (not C * Lambda).
    arc = np.column_stack([1.0 + vs[:, 1], -vs[:, 2],
                           np.zeros(n), vs[:, 0]])
    norm = np.linalg.norm(arc, axis=1, keepdims=True)
    q_arc = np.where(norm > 1e-12, arc / np.maximum(norm, 1e-12),
                     np.array([0.0, 1.0, 0.0, 0.0]))
    lam = O._conj(O._normalise(q_arc))
    return O._mul(lam, corr_q)


def _align_level_detail(detail, wide_idx, tw_idx):
    """Leveller detail (wide samples) onto correction samples, by index.

    Both index arrays are positions in the full IMU stream, so the
    alignment is exact sample identity -- never a time resample
    (the correction stamps are sync-shifted, the leveller's are
    raw). Returns (up, valid, spans, roll_tau) on tw_idx: samples
    outside the wide context are invalid, spans clipped to the
    correction domain with their bridged flag.
    """
    from steadycut.stabilization.vqf_level import LEVEL_TAU_S
    wide_idx = np.asarray(wide_idx)
    tw_idx = np.asarray(tw_idx)
    n_tw = len(tw_idx)
    up = np.full((n_tw, 3), np.nan)
    valid = np.zeros(n_tw, bool)
    roll_tau = np.full(n_tw, LEVEL_TAU_S)
    if len(wide_idx) and n_tw:
        pos = np.searchsorted(wide_idx, tw_idx)
        inside = np.zeros(n_tw, bool)
        cand = pos < len(wide_idx)
        if cand.any():
            inside[cand] = wide_idx[pos[cand]] == tw_idx[cand]
        if inside.any():
            up[inside] = detail["up"][pos[inside]]
            valid[inside] = np.asarray(detail["valid"],
                                       bool)[pos[inside]]
            roll_tau[inside] = np.asarray(
                detail["roll_tau"], float)[pos[inside]]
    bridged_set = {tuple(s) for s in detail.get("bridged_spans", [])}
    spans = []
    for a, b in detail.get("spans", []):
        if not (0 <= a < len(wide_idx)) or not (0 <= b < len(wide_idx)):
            continue
        ta = int(np.searchsorted(tw_idx, wide_idx[a]))
        tb = int(np.searchsorted(tw_idx, wide_idx[b], side="right")) - 1
        if tb >= 0 and ta < n_tw and tb >= ta:
            spans.append((ta, tb, (int(a), int(b)) in bridged_set))
    return up, valid, spans, roll_tau


class WorldPathRefused(Exception):
    """The VQF world frame is unusable on this window: carry the reason and
    the numbers for the certificate so the caller can fall back to legacy."""

    def __init__(self, reason, info):
        super().__init__(reason)
        self.info = info


def _median_filter_reflect(x, k):
    """1-D median filter with scipy.ndimage ``mode='reflect'`` semantics.

    ``reflect`` repeats the edge sample (numpy ``symmetric`` padding),
    the window extends ``k // 2`` samples left of each output, and the
    result is the ``k // 2``-th smallest window value -- the upper
    middle for even ``k``, never an average of the two middles.
    Windows are partitioned in chunks so a wide window (k=1000 over a
    10-minute 200 Hz stream) stays bounded instead of materialising
    every window at once.
    """
    x = np.asarray(x)
    n = len(x)
    if k <= 1 or n == 0:
        return x.copy()
    half = k // 2
    xp = np.pad(x, (half, k - 1 - half), mode="symmetric")
    windows = sliding_window_view(xp, k)
    out = np.empty(n, dtype=x.dtype)
    rows = max(1, (1 << 22) // k)
    for s in range(0, n, rows):
        e = min(n, s + rows)
        out[s:e] = np.partition(windows[s:e], half, axis=1)[:, half]
    return out


def correction_world_axes(t, gyro, accel, axis_map, psi_tau_s, pitch_tau_s,
                          roll_tau_s, holder=(35.0, 10.0, 30.0),
                          gate_deg=8.0, sel=None):
    """(yaw, pitch, roll) correction from the VQF world frame + holder info.

    The attitude comes from VQF quat6D (world +Z up), never from
    gyro-only integrate(): on real rides integrate() departs from VQF's
    up by tens of degrees inside one window, so a leash built on it
    holds a fantasy direction. Returns ((qy, qp, qr), info) in the same
    tuple shape and sign convention as correction_axes; info carries the
    holder mask/runs, the accel-agreement gate value, and the taus.

    sel: optional boolean mask over the input samples scoping the gate
    median to the delivery window inside the run (as level_shifts
    takes). Pass the padded context the attitude needs to settle and
    sel on the delivered samples; VQF still runs on every sample
    handed in. sel=None scopes the gate to every sample handed in,
    which is the delivery window itself when the input already is
    delivery-only.

    Refuses (WorldPathRefused) when the attitude disagrees with the
    accelerometer: the MEDIAN over the selected samples of the angle
    between attitude-up and 5 s accel medians above gate_deg. Median,
    not p95: the p95 tail is rotation inside the median window
    (legitimate abrupt-motion transitions), while a wholesale-diverged VQF
    moves the median. A refused window falls back to the legacy path,
    never to a degraded world frame.
    """
    import vqf
    from steadycut.stabilization import orientation as O
    from steadycut.stabilization.vqf_level import _handed_signs, quat_to_mat
    t = np.asarray(t, float)
    if sel is None:
        sel_mask = None
    else:
        sel_mask = np.asarray(sel, bool)
        if sel_mask.shape != t.shape:
            raise ValueError(
                f"sel mask shape {sel_mask.shape} does not match "
                f"{t.shape} samples")
        if not sel_mask.any():
            raise ValueError("sel mask selects no delivery samples")
    (pc, ps), (rc, rs), (gc, gs) = _handed_signs(axis_map)
    gyr = np.radians(np.column_stack([ps * gyro[:, pc], rs * gyro[:, rc],
                                      gs * gyro[:, gc]]))
    acc = np.column_stack([ps * accel[:, pc], rs * accel[:, rc],
                           gs * accel[:, gc]])
    dt = float(np.median(np.diff(t)))
    out = vqf.offlineVQF(np.ascontiguousarray(gyr), np.ascontiguousarray(acc),
                         None, dt)
    q_w = np.asarray(out["quat6D"], float)
    if not np.all(np.isfinite(q_w)):
        raise ValueError("non-finite VQF attitude")
    R = quat_to_mat(q_w)
    up_att = R[:, 2, :]  # body components of world-up (row 2)
    an = acc / (np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12)
    k = max(1, int(round(5.0 / dt)))
    med = np.column_stack([_median_filter_reflect(an[:, i], k)
                           for i in range(3)])
    med = med / (np.linalg.norm(med, axis=1, keepdims=True) + 1e-12)
    gate = np.degrees(np.arccos(np.clip(
        np.einsum("ij,ij->i", up_att, med), -1.0, 1.0)))
    # The gate median scopes to the delivery samples sel selects; the
    # padded samples still fed the VQF/accel-median context above.
    gate_values = gate if sel_mask is None else gate[sel_mask]
    info = {"gate_med_deg": float(np.median(gate_values)),
            "gate_deg": gate_deg, "holder": tuple(holder),
            "psi_tau_s": psi_tau_s, "pitch_tau_s": pitch_tau_s,
            "roll_tau_s": roll_tau_s}
    if info["gate_med_deg"] > gate_deg:
        raise WorldPathRefused(
            f"attitude-up vs accel median {info['gate_med_deg']:.1f} deg "
            f"> {gate_deg} deg",
            info)
    q_trend, hinfo = O.smooth_world_trend(t, q_w, psi_tau_s, pitch_tau_s,
                                          roll_tau_s, holder)
    info["holder_runs"] = hinfo["holder_runs"]
    info["holder_seconds"] = sum(b - a for a, b in hinfo["holder_runs"])
    rv = np.degrees(O.to_rotvec(O.relative(q_w, q_trend)))
    # NO axis-map signs on pitch/roll: the VQF inputs were already signed,
    # so those rotvec components are natively in correction_axes' signed
    # output convention (rotation about the signed axis by the signed
    # angle is the same physical rotation). correction_axes integrates
    # UNSIGNED columns and signs at the end; signing here AGAIN flips
    # axes (X4 signs are all -1) and the holder drives the view into the
    # tour instead of out of it. Yaw alone keeps a derived factor: the
    # handedness fix in _handed_signs negates the gravity sign iff the
    # signed frame has det -1, so yaw reads (sy*sg)*rv_z from the two
    # conventions, never a fitted constant. Permutation: VQF (x, y, z)
    # carries signed (pitch, roll, gravity) columns; correction_axes'
    # body is (pitch, yaw, roll) = (x, z, y).
    yaw_sign = axis_map.yaw[1] * gs
    return (yaw_sign * rv[:, 2], rv[:, 0], rv[:, 1]), info


def build_gyro_path(spec: ClipSpec, stamp_offset_ms: float = 0.0,
                    corner_hz: float = 0.15, drift_ppm: float = 0.0,
                    drift_ref_s: float = 0.0, yaw_corner_hz=None,
                    yaw_adaptive_hz=None, pitch_tau_s=None, out_info=None,
                    level_vqf: bool = False,
                    static_level: bool = False):
    """Stabilisation corrections for a clip, thinned. Framing pitch is
    NOT applied here: the returned StabPath carries the gyro correction
    only, and compose_slots adds the framing pitch when the renderer
    slots are built.

    corner_hz 0.15 is the MEASURED production default (see correction_axes);
    it lives here as well as on the CLI flag so that a tool calling this
    directly evaluates production rather than a configuration nobody runs.

    stamp_offset_ms shifts the gyro stamps (the per-file sync calibration):
    path value at video time V uses gyro stamped V-offset... precisely, the
    stamps move by +offset, so V reads the sample stamped V-offset. A measured
    lag of -80ms (gyro(t-80) explains frame t) therefore wants +80 here.

    drift_ppm handles IMU/video clock drift (measured -100ppm on one file:
    lag grows -30ms per 300s). The stamp shift becomes
    offset + drift_ppm*1e-6*(V - drift_ref_s)*1000 ms. Fit per file with
    fit_drift(); do not copy across files.

    STATUS: UNVALIDATED -- a direct offset sweep at the far end of the file
    (+60/+80/+100/+120ms) puts the minimum at +80..+100, indistinguishable
    from the +80 that wins 600s earlier, while the scan trend predicted +130
    (which scores worse than raw). So the scan trend does NOT transfer to the
    render; the true offset is constant within measurement noise (<=35ppm)
    and the trend's mechanism is unidentified. Do NOT pass nonzero drift_ppm
    until a render verifies it.

    Levelling is opt-in per backend flag (the CLI passes its choices;
    direct callers keep the unleveled correction path): level_vqf runs
    the VQF leveller on the wide IMU context and COMPOSES its
    levelling rotation into the correction rotation before the one
    Euler encode (the path is marked pitch_is_levelled); static_level
    composes the measured static roll as a constant rotation the
    same way when the VQF backend did not apply. Both record what
    ran in out_info under "level_vqf"/"level" for the caller's
    certificate. A degraded VQF backend (turn-majority with
    unbridged spans shipping on their constant hold) still applies
    and carries its flag in the info; a refused one leaves the
    correction rotation untouched -- encode(C) alone, bit-identical
    to the no-level path -- and a static shift requested alongside
    still applies as the fallback. A pitch depression is framing,
    not levelling:
    it rides on the Aim pitch in projection (framing.aim), so it is
    not a builder input.

    Levelling composes into the correction rotation before the
    single Euler encode. Replacing the encoded pitch/roll slots after
    thinning breaks the rotation triple: the kept yaw slot is not an
    independent yaw correction -- at large correction angles the
    rotvec->Euler components remix -- so discarding the fast
    pitch/roll correction components re-acquires raw motion in the
    delivered view. Composing one rotation and encoding it once
    keeps the fast correction whole.
    """
    from steadycut.ingest.telemetry import read_telemetry
    from steadycut.stabilization import orientation as O
    from steadycut.stabilization.path import PathPoint, StabPath, thin
    imu = read_telemetry(str(spec.source), profile=spec.profile)
    base = imu.time_s - spec.start
    shift = (stamp_offset_ms
             + drift_ppm * 1e-6 * (base + spec.start - drift_ref_s) * 1000.0)
    t = base + shift / 1000.0
    mask = (t >= -15) * (t <= spec.duration + 15)
    tw, gw = t[mask], imu.gyro[mask]
    tau = 1.0 / (2.0 * math.pi * corner_hz)
    yaw_tau = (1.0 / (2.0 * math.pi * yaw_corner_hz)
               if yaw_corner_hz and yaw_corner_hz != corner_hz else None)
    if yaw_adaptive_hz and yaw_tau:
        yaw_tau = (yaw_tau, 1.0 / (2.0 * math.pi * yaw_adaptive_hz))
    axis_map = spec.profile.axis_map if spec.profile is not None else None
    world_info = None

    def _legacy_corr_q():
        # Signed rotvec components, then the same quat the encode
        # has always built from them (see _corr_quat).
        qy0, qp0, qr0 = O.correction_axes(tw, gw, tau, axis_map,
                                          yaw_tau_s=yaw_tau)
        return _corr_quat(qp0, qy0, qr0)

    if pitch_tau_s is not None and axis_map is not None:
        # Travel-holder path: heading rides the production leash, pitch the
        # slow holder leash, roll production. Refusal falls back to legacy.
        try:
            # The gate median scopes to the delivery samples inside
            # the +-15 s run; VQF still settles on the padded context.
            sel = (tw >= 0.0) & (tw < spec.duration)
            (wy, wp, wr), world_info = correction_world_axes(
                tw, gw, imu.accel[mask], axis_map, tau, pitch_tau_s, tau,
                sel=sel)
            # The world correction is a rotation here, not slots:
            # levelling composes against it below and the one encode
            # at the end serves both paths identically.
            corr_q = _corr_quat(wp, wy, wr)
        except WorldPathRefused as e:
            world_info = {"refused": str(e), **e.info}
            corr_q = _legacy_corr_q()
        except Exception as exc:
            # A VQF failure (missing module, non-finite attitude) is a
            # refusal of this path, not a crash after the sync spend:
            # record the reason and serve the legacy correction.
            world_info = {"refused": "vqf world path failed: "
                        f"{type(exc).__name__}: {exc}"}
            corr_q = _legacy_corr_q()
    else:
        corr_q = _legacy_corr_q()
    if out_info is not None and world_info is not None:
        out_info["world_path"] = world_info
    # Levelling composes here, at IMU rate, BEFORE the encode and
    # the thin: one slot rotation per sample, encoded once below.
    slot_q = corr_q
    pitch_is_levelled = False
    level_vqf_applied = False
    if level_vqf:
        from steadycut.stabilization import vqf_level as _vl
        # WIDE context for the attitude (q0 needs a steady second);
        # sel scopes duty/refusal to the delivery window. The leveller
        # runs on the full IMU stamps, never the +-15s correction mask.
        m = ((imu.time_s >= spec.start - 60.0)
             & (imu.time_s < spec.start + spec.duration + 60.0))
        w = ((imu.time_s[m] >= spec.start)
             & (imu.time_s[m] < spec.start + spec.duration))
        # Slower than the level-smoothing corner, the base roll is
        # already on the slow trend the level carries, so the settled
        # samples ride the fast adaptive tau; faster, they ride
        # LEVEL_TAU_S. The corner lives here, so the predicate needs
        # no copy elsewhere. This predicate now only selects the
        # settled tau (the certificate records it composed(...-tau)):
        # with a fast corner the trend already carries the slow tilt,
        # so the composed slot matches either former treatment of
        # the settled roll -- adding the levelling shift to the
        # trend roll, or replacing the fast roll slot with the
        # settled trend roll after thinning.
        #
        # The adaptive settled roll tau (LEVEL_TAU_SETTLED_S,
        # outside frozen spans) applies only on those same
        # former-replacement windows: the effective corner (the
        # policy corner, or --corner when given) already sat under
        # the tau-3 corner before the adaptive tau existed -- ski
        # at its 0.02 Hz policy corner, say. Everywhere else the
        # leveller is handed LEVEL_TAU_S, so its smoothing and the
        # tau selection above are exactly the pre-adaptive ones. A
        # degraded window the leveller ships still reports the
        # effective settled tau it used (3.0 s) in its info.
        roll_replace = corner_hz < 1.0 / (
            2.0 * math.pi * _vl.LEVEL_TAU_S)
        settled_tau_s = (_vl.LEVEL_TAU_SETTLED_S if roll_replace
                         else _vl.LEVEL_TAU_S)
        detail = None
        try:
            _sh, _psh, li, detail = _vl.level_shifts_with_up(
                imu.time_s[m], imu.gyro[m], imu.accel[m], axis_map,
                sel=w, settled_tau_s=settled_tau_s)
        except Exception as exc:
            # level_shifts_with_up already turns VQF failures (missing
            # module, non-finite samples) into refusals; this guards
            # the boundary itself so nothing escapes mid-render either.
            li = {"refused": f"vqf level failed: "
                  f"{type(exc).__name__}: {exc}"}
            detail = None
        if "refused" in li or detail is None:
            if out_info is not None:
                out_info["level_vqf"] = {"applied": False, "info": li}
        else:
            # Align by IMU INDEX, never by resampling in time: the
            # correction runs on stamp-shifted stamps, the leveller
            # on raw ones, and only the shared sample cancels the
            # fast correction in the view up.
            up_tw, valid_tw, spans_tw, tau_tw = _align_level_detail(
                detail, np.flatnonzero(m), np.flatnonzero(mask))
            slot_q = _level_slot_q(corr_q, tw, up_tw, valid_tw,
                                   spans_tw, tau_tw)
            pitch_is_levelled = True
            level_vqf_applied = True
            roll_mode = ("composed(replace-tau)" if roll_replace
                         else "composed(add-tau)")
            if out_info is not None:
                out_info["level_vqf"] = {"applied": True, "info": li,
                                         "roll_mode": roll_mode}
    if static_level and not level_vqf_applied:
        # The static shift as a constant roll rotation composed into
        # the correction before encode, on the view side like the
        # VQF slot (Rz(shift) * slot_q), in place of adding it to the
        # encoded roll slot afterwards.
        from steadycut.stabilization.level import measure_shift
        lv = measure_shift(imu, spec.start, spec.duration, axis_map)
        lam = O.from_rotvec(np.column_stack([
            np.zeros(len(tw)), np.zeros(len(tw)),
            np.full(len(tw), np.radians(lv["shift_deg"]))]))
        slot_q = O._mul(lam, slot_q)
        if out_info is not None:
            out_info["level"] = lv
    qy, qp, qr = _v360_from_quat(slot_q)
    raw = [PathPoint(t=float(tt), yaw=float(y), pitch=float(p),
                     roll=float(r), fov=spec.fov)
           for tt, y, p, r in zip(tw, qy, qp, qr)]
    # PathPoint and ControlPoint share the shape; thin selects by time
    # only, so dropping the framing pitch from the pitch slot here
    # cannot change which points survive. The renderer boundary takes
    # ControlPoint, built by compose_slots at compose time.
    points = thin(raw, 0.05)
    return StabPath(tuple(points), pitch_is_levelled=pitch_is_levelled)


def compose_slots(stab_path: StabPath, framing_pitch: float):
    """Renderer slots from a StabPath and a framing pitch alone.

    The framing-only spelling of framing.aim.compose: the Aim
    carries just the framing pitch, so the slot pitch is the
    correction pitch plus it -- except on a levelled path, whose
    pitches already are the absolute levelled slot pitches and
    pass through unchanged (the Aim pitch base is zero there; see
    framing.aim for the merged pitch semantics). Yaw, roll, t and
    fov pass through unchanged. Callers with yaw biases, a pitch
    aim or depression, or world anchors build the Aim directly and
    call compose().
    """
    from steadycut.framing.aim import build_aim, compose
    return compose(build_aim(stab_path, framing_pitch), stab_path)


def fit_drift(points: list[tuple[float, float]]) -> tuple[float, float]:
    """Fit lag(t) scan points, return STAMP-SHIFT parameters for build_gyro_path.

    points: (file_time_s, lag_ms) from sync scans spread over the file.
    The scan reports lags (gyro(t+lag) explains frame t); the path builder
    takes shifts (add to stamps), which are the negation. This returns the
    negated fit directly: (shift0_ms at ref, shift_ppm), ref = first point.
    Needs 2+ spread points; clustered points make the slope noise.
    """
    if len(points) < 2:
        raise ValueError("drift fit needs 2+ spread sync points")
    ref = points[0][0]
    xs = np.array([p[0] - ref for p in points])
    ys = np.array([p[1] for p in points])
    a = np.stack([np.ones_like(xs), xs], axis=1)
    sol, *_ = np.linalg.lstsq(a, ys, rcond=None)
    return float(-sol[0]), float(-sol[1] * 1e6 / 1000.0)


def render_path(spec: ClipSpec, points, dst: str | Path,
                preset: str = "ultrafast",
                horizon_lock: bool = False,
                horizon_pred_up=None,
                horizon_coverage=None,
                shift_lens: bool = False,
                shift_lens_coverage=None,
                shift_lens_alpha: float = 1.0,
                shift_lens_coverage_taper=None) -> Path:
    """Render a clip along a correction path.

    `horizon_lock` forwards to render()'s pixel corrective layer;
    it stays off unless the caller is serving a subject track (the
    CLI decides, with env STEADYCUT_NO_HORIZON_LOCK as opt-out), so
    POV/base-path renders through here are bit-identical. The lock
    acts only inside `horizon_coverage` (absolute-aim interval on
    the points clock); no coverage means the lock stays off.

    `shift_lens` likewise forwards to render()'s level-axis + crop
    transform; it stays off by default, serving included (CLI
    gate: STEADYCUT_SHIFT_LENS opt-in for subject-track renders,
    STEADYCUT_NO_SHIFT_LENS veto), and acts only inside
    `shift_lens_coverage`. `shift_lens_coverage_taper` (entry_s,
    exit_s) makes its alpha ride the coverage taper weight instead
    of stepping at the coverage edges.
    """
    from steadycut.render.reframe import render as _render
    _render(spec.source, dst, points, start=spec.start,
            duration=spec.duration, size=spec.size, preset=preset,
            geometry=spec.profile.lens if spec.profile is not None else None,
            stitch=spec.stitch, horizon_lock=horizon_lock,
            horizon_pred_up=horizon_pred_up,
            horizon_coverage=horizon_coverage,
            shift_lens=shift_lens,
            shift_lens_coverage=shift_lens_coverage,
            shift_lens_alpha=shift_lens_alpha,
            shift_lens_coverage_taper=shift_lens_coverage_taper)
    return Path(dst)


def far_field_motion(video: str | Path,
                     render_size: tuple[int, int] = (960, 720),
                     track_size: tuple[int, int] = (1280, 960)) -> np.ndarray:
    """Per-frame FAR-field vertical motion at RENDER scale, in pixels.

    The far field can only move when the camera ROTATES -- there is no parallax
    at a hundred metres -- so this is the landscape number, and the only one a
    rotation correction can move at all. Measured with the ORB + RANSAC
    estimator: on foliage phase correlation reads r ~= -0.18 where this reads
    ~= -0.9, which is why the estimator matters and not just the region.
    """
    traj = track_far(video)
    return traj.deltas[:, 1] * (render_size[1] / track_size[1])


def far_field_score(video: str | Path, **kw) -> dict:
    """RMS and frame-to-frame jitter of the far field, in render pixels.

    Two numbers because they are two faults: RMS is how far the landscape
    moves (sway and drift), jitter is how much it shakes between frames. A
    correction can remove one without the other, and a single blended "bounce"
    number cannot say which happened.
    """
    dy = far_field_motion(video, **kw)
    if dy.size < 2:
        return {"rms_px": float("nan"), "jitter_px": float("nan"),
                "frames": int(dy.size)}
    return {"rms_px": float(np.std(dy)),
            "jitter_px": float(np.std(np.diff(dy))),
            "frames": int(dy.size)}


def roll_score(video: str | Path) -> dict:
    """Residual in-plane ROLL of a clip, in degrees per frame.

    The certificate carried two far-field numbers -- both measures of how far
    the LANDSCAPE translates -- and no roll at all, so the axis a viewer notices
    first had no column: a delivered clip can bank ten degrees within five
    seconds while the certificate reads clean, and the tuning effort then goes
    to the axis that happens to have a number. This is the roll analogue of
    far_field_score, on the same validated ORB estimator, so the two read
    together.

    It is the BETWEEN-FRAME rotation, not the absolute bank: a constant bank is
    a framing property (and is what a horizon lock is for), whereas the
    frame-to-frame rotation is the roll shake this column exists to catch. The
    absolute bank needs a world vertical, which no render carries.
    """
    from steadycut.metrics.rotate import rotation_series
    from steadycut.render.reframe import source_size

    deg, _ = rotation_series(video, size=source_size(video))
    deg = np.asarray(deg, dtype=float)
    deg = deg[np.isfinite(deg)]
    if deg.size < 2:
        return {"rms_deg_per_frame": float("nan"),
                "mean_abs_deg_per_frame": float("nan"),
                "max_abs_deg_per_frame": float("nan"),
                "frames": int(deg.size)}
    return {"rms_deg_per_frame": float(deg.std()),
            "mean_abs_deg_per_frame": float(np.abs(deg).mean()),
            "max_abs_deg_per_frame": float(np.abs(deg).max()),
            "frames": int(deg.size)}


def bounce_of_traj(traj: Traj) -> tuple[float, float]:
    """(bounce, y-mean) straight from a trajectory, no video needed."""
    dy = traj.deltas[:, 1]
    return float(np.diff(dy).std()), float(np.abs(dy).mean())


def residual_correction(traj: Traj, sigma: float = 4.0,
                         bound: float = 12.0,
                         render_size: tuple[int, int] = (960, 720),
                         track_size: tuple[int, int] = (1280, 960),
                         fit_rotation: bool = False) -> np.ndarray:
    """Bounded 2D residual correction per frame: (N, dx, dy, dtheta) at render
    scale. Smoothed residual minus residual, rescaled to the honesty bound.

    A hard clip on a smooth oscillation squares it: every bound crossing
    becomes a rail-to-rail teleport (up to 2*bound between frames) that
    injects high-frequency jitter instead of removing shake (measured:
    bound-12 output 44.8 px on a 21.2 px input). So when a large fraction
    of frames would clip, the bound is applied as a single rescale of the
    whole series, preserving the correction shape exactly; rare spikes
    keep the hard clip (isolated single-frame clips cannot build an
    oscillation). Whenever the series already fits, both paths are the
    identity.

    fit_rotation=False (default) zeroes the dtheta column: the ORB
    rotation estimate is noise-dominated on real footage (measured
    1.25 deg/frame against ~0.17 deg/frame of real head roll, corr
    +0.2 with pixel roll), and applying it injects rotation jitter
    on both axes (knock mid 12.6/12.4 -> 10.8/11.0, ghost mid
    12.6/12.4 -> 10.6/9.6 with it off). Pass True only where a
    rotation residual is proven and the tracker earns it.
    """
    pos = accumulate(traj)
    sm = np.stack([gsmooth(pos[:, i], sigma) for i in range(3)], axis=1)
    corr = sm - pos
    sx = render_size[0] / track_size[0]
    corr[:, 0] *= sx
    corr[:, 1] *= render_size[1] / track_size[1]
    mag = np.abs(corr[:, :2]).max()
    if mag > bound:
        # Two regimes: an oscillation that keeps crossing the bound would
        # be squared into rail-to-rail teleports by a hard clip (measured:
        # bound-12 output 44.8 px on a 21.2 px input), so rescale the whole
        # series and preserve its shape. Rare spikes get the hard clip:
        # isolated single-frame clips cannot build an oscillation.
        frac = np.mean(np.abs(corr[:, :2]) >= bound)
        if frac > 0.05:
            tail = np.quantile(np.abs(corr[:, :2]), 0.995)
            if tail > 0:
                corr[:, :2] *= min(1.0, bound / tail)
    corr[:, :2] = np.clip(corr[:, :2], -bound, bound)
    if not fit_rotation:
        corr[:, 2] = 0.0
    return corr


def align_corrections(corr: np.ndarray, n_frames: int) -> np.ndarray:
    """One correction per frame, from a per-interval trajectory.

    Correction row j belongs to frame j, so the index pairing is the property
    to preserve -- never the length for its own sake.

    The trajectory is counted through cv2 and the pixels come from ffmpeg's
    rawvideo pipe, and on some files those two disagree by one frame at the END
    (measured: six files agreed exactly, others differ). The frames both agree
    on keep their own row; a surplus frame gets no correction, and a surplus
    correction row is dropped. Padding or trimming at the head instead would
    shift every correction one frame late against its frame, and a correction
    one frame late injects motion rather than removing it. Any mismatch beyond
    one frame is a real inconsistency and raises.
    """
    if len(corr) == n_frames:
        return corr
    if len(corr) == n_frames - 1:
        return np.vstack([corr, np.zeros((1, corr.shape[1]))])
    if len(corr) == n_frames + 1:
        return corr[:-1]
    raise ValueError(f"frames {n_frames} != corrections {len(corr)}")


def warp_video(src_video: str | Path, dst_video: str | Path,
               corr: np.ndarray, size: tuple[int, int] = (960, 720),
               zoom: float = 1.05, fps: float | None = None) -> Path:
    """Apply a per-frame (dx, dy, dtheta) correction with a margin zoom.

    The zoom hides the sampling borders large shifts expose (5% covers ~24px
    horizontal / ~18px vertical at 960x720); it costs field of view, stated
    here rather than hidden. fps is probed from the source when not given.

    One correction per frame is an invariant rather than a convenience: the
    tracker emits one row per frame interval so that row j belongs to frame j,
    and the length check is what caught that being violated (a frame that could
    not be matched used to drop its row, shifting every later correction one
    frame late).
    """
    w, h = size
    if fps is None:
        from steadycut.render.reframe import source_fps
        fps = source_fps(str(src_video))
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(src_video), "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    n = len(raw) // (w * h * 3)
    fr = np.frombuffer(raw[:n * w * h * 3], np.uint8).reshape(n, h, w, 3)
    corr = align_corrections(corr, n)
    enc = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
         "-framerate", f"{fps:.6f}".rstrip("0").rstrip(".") or "30",
         "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
         str(dst_video)], stdin=subprocess.PIPE)
    assert enc.stdin is not None
    cx, cy = w / 2, h / 2
    for i in range(n):
        dx, dy, th = (float(corr[i, 0]), float(corr[i, 1]),
                      float(corr[i, 2]))
        m = cv2.getRotationMatrix2D((cx, cy), th, zoom)
        m[0, 2] += dx
        m[1, 2] += dy
        enc.stdin.write(cv2.warpAffine(fr[i], m, (w, h),
                                       flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
                        .tobytes())
    enc.stdin.close()
    enc.wait()
    if enc.returncode != 0:
        raise RuntimeError(f"encode failed rc={enc.returncode}")
    return Path(dst_video)


def hybrid_correct(src_video: str | Path, dst_video: str | Path,
                   sigma: float = 1.0, bound: float = 12.0,
                   zoom: float = 1.05, fit_rotation: bool = False) -> Traj:
    """Bounded 2D residual pass over an already gyro-stabilised clip.

    sigma 1.0 is measured on real trail footage, not chosen by taste. Across nine
    windows -- three rides, at 35, 50 and 65 percent of each -- the far-field
    residual ratio (corrected over raw) came out at 0.83 for sigma 1, 0.86 for
    sigma 2, 0.95 for sigma 4 and 1.37 for the sigma 8 this used to ship, and the
    sigma 1 setting helped on 6 of 6 windows held out of the tuning set. The
    previous value was a ten-frame synthetic jitter sweep, and on a trail the
    dominant tracked motion is partly the rider's own machine and swaying
    foliage, so smoothing it hard warps the frame toward a camera path that does
    not exist. Less smoothing is the correct amount here, not a retreat: the
    pass still removes about a sixth of the residual.
    """
    traj = track_far(src_video)
    corr = residual_correction(traj, sigma=sigma, bound=bound,
                              fit_rotation=fit_rotation)
    warp_video(src_video, dst_video, corr, zoom=zoom)
    return traj


def stabilize_image_only(source: str | Path, output: str | Path,
                         start: float, duration: float, *,
                         sigma: float = 1.0, bound: float = 12.0,
                         zoom: float = 1.05, preset: str = "ultrafast",
                         workdir: str | Path | None = None) -> dict:
    """Image-only stabilisation for footage with no usable telemetry.

    The bounded 2D residual pass IS the stabiliser here: cut the window
    (input seek, snapped to the frame grid), track the far field, warp by the
    smoothed-minus-raw difference with the margin zoom. No reframe, no gyro.
    Returns the raw and corrected far-bounce -- so the caller can state
    whether the pass helped on THIS window -- and the median inlier count as
    the tracking-strength certificate.
    """
    from steadycut.render.reframe import snap_to_frame, source_fps, source_size
    tmp = (Path(workdir) if workdir
           else Path(tempfile.mkdtemp(prefix="steadycut-l3-")))
    tmp.mkdir(parents=True, exist_ok=True)
    fps = source_fps(str(source))
    cut = tmp / "window.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-ss", f"{snap_to_frame(start, source):g}", "-t", f"{duration:g}",
         "-i", str(source), "-an",
         "-c:v", "libx264", "-preset", preset, "-crf", "18", str(cut)],
        check=True)
    traj = track_far(cut)
    corr = residual_correction(traj, sigma=sigma, bound=bound)
    warp_video(cut, output, corr, size=source_size(cut), zoom=zoom, fps=fps)
    fixed = track_far(output)
    raw_bounce, _ = bounce_of_traj(traj)
    fixed_bounce, _ = bounce_of_traj(fixed)
    # Keep the better of the two. Measured on real trail footage, from the middle
    # of three rides at three fractions of each: the pass made the far-field
    # residual WORSE on 9 of 9 windows, by 3 to 51 percent. The pass is tuned
    # against a clean 5 Hz synthetic jitter, and singletrack is not that: parallax
    # between canopy and trail, a rider in the near field, and foliage that moves
    # for reasons unrelated to the camera.
    #
    # So when it does not help, deliver the raw cut rather than the degraded one.
    # A warning is not a fallback: the previous behaviour warned and still shipped
    # the worse file, so the default output of this mode was the bad one.
    kept = "corrected"
    if fixed_bounce >= raw_bounce:
        import shutil
        shutil.copyfile(cut, output)
        kept = "raw"
    return {"output": Path(output),
            "raw_bounce": raw_bounce,
            "corrected_bounce": fixed_bounce,
            "kept": kept,
            "inliers_med": float(np.median(traj.inliers))}


@dataclass
class ClipResult:
    """Everything a finished clip leaves behind, numerically."""
    video: Path
    sync: SyncResult | None = None
    residual_traj: Traj | None = None
    far_bounce: float = float("nan")
    far_ymean: float = float("nan")
    notes: list = field(default_factory=list)
