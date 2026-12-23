"""Manual fixed-view hold: freeze the delivered view over one segment.

The hold law works in the renderer's slot frame. For a slot quaternion
the renderer acts on sphere content as (measured by sent-angle probe
renders, residual <= 0.06 deg)

    Psi_F(slot) = Rx(yaw_s) Rz(pitch_s) Ry(roll_s),

with (yaw_s, pitch_s, roll_s) the sent v360 angles,
``_v360_from_quat(slot)`` in core.pipeline. The camera's relative
rotation since the segment reference, in the same frame F, is DELTA_F,
modelled from a separately scaled gyro integration q_s:

    q_s(t)      = integrate(t, unsigned_axis_columns * scales)
    rel_s(t)    = conj(q_s(t_ref)) (x) q_s(t)
    DELTA_F(t)  = M_F R(rel_s(t)) M_F^T

and the held slot solves

    Psi_F(slot_hold(t)) = Psi_F(slot_anchor) @ DELTA_F(t)^-1,

so the delivered view Psi_F(slot) @ DELTA_F(t) is constant over the
segment. The anchor delivered rotation is the sign-aligned mean of the
unheld delivered rotation over the first second of the segment --
a plain mean, not a robust estimator: a single noisy knot in that
first second moves the frozen view by its share of the mean. Entry
and exit blend unheld -> hold -> unheld by slerp of
the slot quaternions under a trapezoidal weight (1 s ramps), so the
slots equal the unheld slots exactly at and outside the segment bounds.

The scales and M_F are a per-window fitted gauge (see
hold_autofit): fitted at render time from this render's own slots,
gyro and registration stills, consumed by this law once, and recorded
only in the render certificate. They are not persisted anywhere and
never transferred between windows -- render measurements showed a
gauge fitted on one window does not freeze another. They are not a
gyro gain: applied inside the production integrator they do not
reproduce this law, and per-axis slope regressions of delivered
motion on gyro increments do not recover them across clips. They are
not a physical mount either: as fitted, M_F is improper (a proper
rotation composed with diag(1, 1, -1)). The gauge is one
representative of an equivalence class of (scales, mount, renderer
form) triples that fit the anchor-still measurements of its window;
only the manual hold reads it, and the production integrator and
every non-hold render are untouched by its presence.

Hold length is not capped, but segments longer than HOLD_WARN_S warn
on stderr and in the certificate: the closed-loop gate validates the
freeze at sampled times inside the segment, and beyond the sampled
evidence gyro bias over minutes is unbounded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from steadycut.stabilization import orientation as O
from steadycut.stabilization.vqf_level import quat_to_mat

HOLD_WARN_S = 15.0
HOLD_MIN_S = 10.0
BLEND_S = 1.0


@dataclass(frozen=True)
class HoldGauge:
    """One window's fitted hold gauge: scales + mount, nothing else.

    `scales` are the (pitch, yaw, roll) factors of the hold-only scaled
    integration q_s, applied to the UNSIGNED axis-map gyro columns
    (signs not applied separately; in this gauge a scale may read
    negative). `mount` is M_F, the 3x3 matrix conjugating the scaled
    relative rotation into renderer frame F. Neither is a production
    quantity or a persisted record: fit_hold in hold_autofit fits a
    gauge for the render window in hand, this law consumes it once,
    and the certificate is its only record. See the module docstring.
    """

    scales: tuple[float, float, float]
    mount: tuple[tuple[float, float, float], ...]

    def __post_init__(self):
        scales = tuple(float(s) for s in self.scales)
        if len(scales) != 3 or not all(math.isfinite(s) for s in scales):
            raise ValueError(
                f"hold gauge scales must be 3 finite numbers, got {self.scales!r}")
        mount = tuple(tuple(float(v) for v in row) for row in self.mount)
        if len(mount) != 3 or any(len(r) != 3 for r in mount):
            raise ValueError("hold gauge mount must be a 3x3 matrix")
        if not all(math.isfinite(v) for r in mount for v in r):
            raise ValueError("hold gauge mount must be finite")
        object.__setattr__(self, "scales", scales)
        object.__setattr__(self, "mount", mount)

    def to_dict(self) -> dict:
        """Certificate form (plain JSON types): the fitted parameters."""
        return {
            "scales_pitch_yaw_roll": list(self.scales),
            "mount_M_F": [list(r) for r in self.mount],
        }


def parse_hold(text: str) -> tuple[float, float]:
    """Parse a --hold START:END segment (seconds, relative to --start).

    Raises ValueError naming the problem; the caller refuses with it.
    Window-within-clip validation needs the clip duration and lives in
    validate_hold_window.
    """
    if text is None:
        raise ValueError("--hold needs START:END")
    parts = str(text).split(":")
    if len(parts) != 2:
        raise ValueError(
            f"--hold {text!r} is not START:END (one colon, seconds)")
    try:
        start, end = float(parts[0]), float(parts[1])
    except ValueError:
        raise ValueError(
            f"--hold {text!r} START and END must be numbers (seconds)") from None
    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError(
            f"--hold {text!r} START and END must be finite seconds")
    if start < 0:
        raise ValueError(
            f"--hold {text!r} START is negative ({start}s); the segment "
            "is relative to --start, so START >= 0")
    if end <= start:
        raise ValueError(
            f"--hold {text!r} END ({end}s) must be after START ({start}s)")
    return start, end


def validate_hold_window(window: tuple[float, float],
                         duration: float) -> tuple[float, float]:
    """(start, end) must lie inside the render window [0, duration]."""
    start, end = float(window[0]), float(window[1])
    if start < 0 or end > duration:
        raise ValueError(
            f"--hold {start:g}:{end:g} lies outside the render window "
            f"[0, {duration:g}]s (times are relative to --start)")
    return start, end


def validate_hold_length(window: tuple[float, float]) -> tuple[float, float]:
    """Segments under HOLD_MIN_S refuse: the auto-fit coverage gates
    (at least six fit targets 1.5-2 s apart plus interleaved
    validation targets) cannot be met inside a shorter hold."""
    start, end = float(window[0]), float(window[1])
    if end - start < HOLD_MIN_S:
        raise ValueError(
            f"--hold {start:g}:{end:g} is {end - start:g}s, under the "
            f"{HOLD_MIN_S:g}s minimum: fitting needs at least six "
            "registration targets 1.5-2s apart plus interleaved "
            "validation targets, which a shorter hold cannot cover")
    return start, end


def hold_warns(window: tuple[float, float]) -> bool:
    """Long holds warn instead of capping: the anchor is still frozen."""
    return (float(window[1]) - float(window[0])) > HOLD_WARN_S


def hold_weight(t, start: float, end: float,
                blend_s: float = BLEND_S) -> np.ndarray:
    """Trapezoidal hold weight: 0 at/outside the bounds, 1 in the interior.

    Ramps up over [start, start+blend] and down over [end-blend, end];
    a segment shorter than two blends peaks below 1 at its midpoint
    (the two ramps cross), which keeps the weight well-defined and
    continuous for every positive-length segment.
    """
    t = np.asarray(t, float)
    up = (t - float(start)) / blend_s
    down = (float(end) - t) / blend_s
    return np.clip(np.minimum(np.minimum(up, down), 1.0), 0.0, None)


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    out = np.zeros(a.shape + (3, 3))
    out[..., 0, 0], out[..., 1, 1], out[..., 1, 2] = 1.0, c, -s
    out[..., 2, 1], out[..., 2, 2] = s, c
    return out


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    out = np.zeros(a.shape + (3, 3))
    out[..., 0, 0], out[..., 0, 1] = c, -s
    out[..., 1, 0], out[..., 1, 1] = s, c
    out[..., 2, 2] = 1.0
    return out


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    out = np.zeros(a.shape + (3, 3))
    out[..., 0, 0], out[..., 0, 2] = c, s
    out[..., 1, 1] = 1.0
    out[..., 2, 0], out[..., 2, 2] = -s, c
    return out


def psi_f_from_sent(yaw_deg, pitch_deg, roll_deg) -> np.ndarray:
    """Renderer action Psi_F = Rx(yaw) Rz(pitch) Ry(roll), batched (N, 3, 3).

    The sent angles are the v360 (yaw, pitch, roll) command triple --
    what _v360_from_quat(slot) returns and what a ControlPoint carries.
    """
    y, p, r = (np.radians(np.asarray(a, float))
               for a in (yaw_deg, pitch_deg, roll_deg))
    return _rx(y) @ _rz(p) @ _ry(r)


def sent_from_psi_f(psi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse of psi_f_from_sent: (yaw, pitch, roll) degrees from Psi_F.

    For R = Rx(y) Rz(p) Ry(r): R[0, 1] = -sin(p), R[0, 2]/R[0, 0] give
    tan(r) and R[2, 1]/R[1, 1] give tan(y). Degenerate at pitch +-90
    deg, where y and r are not separable (the same pole every Euler
    reading of this renderer has); framing slots never sit there.
    """
    psi = np.asarray(psi, float)
    pitch = np.degrees(np.arcsin(np.clip(-psi[:, 0, 1], -1.0, 1.0)))
    roll = np.degrees(np.arctan2(psi[:, 0, 2], psi[:, 0, 0]))
    yaw = np.degrees(np.arctan2(psi[:, 2, 1], psi[:, 1, 1]))
    return yaw, pitch, roll


def quat_from_sent(yaw_deg, pitch_deg, roll_deg) -> np.ndarray:
    """Slot quaternions from sent v360 angles (inverse of _v360_from_quat)."""
    y, p, r = (np.radians(np.asarray(a, float))
               for a in (yaw_deg, pitch_deg, roll_deg))
    return O._zxy_to_quat(-y, p, r)


def sent_from_quat(q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sent v360 angles from slot quaternions (the _v360_from_quat encode)."""
    e = O.to_euler_zxy(O._normalise(np.asarray(q, float)))
    return -e[:, 0], e[:, 1], e[:, 2]


def _mat_to_quat_one(r: np.ndarray) -> np.ndarray:
    """One rotation matrix -> (w, x, y, z) quat (Shepperd's method)."""
    tr = float(np.trace(r))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return np.array([0.25 * s,
                         (r[2, 1] - r[1, 2]) / s,
                         (r[0, 2] - r[2, 0]) / s,
                         (r[1, 0] - r[0, 1]) / s])
    i = int(np.argmax(np.diag(r)))
    if i == 0:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        return np.array([(r[2, 1] - r[1, 2]) / s, 0.25 * s,
                         (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
    if i == 1:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        return np.array([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s,
                         0.25 * s, (r[1, 2] + r[2, 1]) / s])
    s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
    return np.array([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s,
                     (r[1, 2] + r[2, 1]) / s, 0.25 * s])


def _mat_to_quat_batch(mats: np.ndarray) -> np.ndarray:
    """Rotation matrices (N, 3, 3) -> quaternions (N, 4); sign arbitrary."""
    mats = np.asarray(mats, float)
    return O._normalise(np.array([_mat_to_quat_one(m) for m in mats]))


def delta_f(t_imu, gyro, axis_map, gauge: HoldGauge,
            t_ref: float) -> np.ndarray:
    """DELTA_F(t) at every IMU sample, referenced to t_ref: (N, 3, 3).

    q_s integrates the UNSIGNED axis-map columns scaled by the gauge
    factors (pitch, yaw, roll) -- the gauge's own integration, through
    the production integrate() unchanged; integrate() itself is not
    modified for the hold.
    """
    t_imu = np.asarray(t_imu, float)
    gyro = np.asarray(gyro, float)
    cols = [axis_map.pitch[0], axis_map.yaw[0], axis_map.roll[0]]
    body = gyro[:, cols] * np.asarray(gauge.scales, float)[None, :]
    q_s = O.integrate(t_imu, body)
    i_ref = int(np.argmin(np.abs(t_imu - float(t_ref))))
    rel_q = O._mul(np.broadcast_to(O._conj(q_s[i_ref][None]), q_s.shape), q_s)
    rot = quat_to_mat(O._normalise(rel_q))
    mount = np.asarray(gauge.mount, float)
    return np.einsum("ij,njk,lk->nil", mount, rot, mount)


def _sample_nearest(t_grid: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """Index of the nearest grid sample for each query time (clipped)."""
    t_grid = np.asarray(t_grid, float)
    idx = np.searchsorted(t_grid, np.asarray(t_query, float))
    idx = np.clip(idx, 0, len(t_grid) - 1)
    prev = np.clip(idx - 1, 0, len(t_grid) - 1)
    take_prev = (np.abs(t_grid[prev] - np.asarray(t_query, float))
                 < np.abs(t_grid[idx] - np.asarray(t_query, float)))
    return np.where(take_prev, prev, idx)


def delivered_f(psi: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Delivered view in frame F: Psi_F(slot) @ DELTA_F(t)."""
    return np.matmul(np.asarray(psi, float), np.asarray(df, float))


def _slerp(q_from: np.ndarray, q_to: np.ndarray,
           w: np.ndarray) -> np.ndarray:
    """Slerp q_from -> q_to by per-sample weights w in [0, 1] (short arc)."""
    q_from = O._normalise(np.asarray(q_from, float))
    q_to = O._normalise(np.asarray(q_to, float))
    sign = np.sign(np.sum(q_from * q_to, axis=1))
    sign = np.where(sign == 0.0, 1.0, sign)
    q_to = q_to * sign[:, None]
    rel = O._mul(O._conj(q_from), q_to)
    return O._normalise(O._mul(q_from, O.from_rotvec(
        O.to_rotvec(rel) * np.asarray(w, float)[:, None])))


def hold_slot_quats(t_knots, pre_hold_sent, t_imu, gyro, axis_map,
                    gauge: HoldGauge, window: tuple[float, float]):
    """Held (blended) slot quaternions for the knot times.

    `pre_hold_sent` is (N, 3) sent (yaw, pitch, roll) degrees at
    `t_knots`; `t_imu`/`gyro` are the render window's IMU stamps and
    raw gyro columns on the same clock (the sync-shifted stamps the
    path points carry). Returns (slot_quats (N, 4), info) where info
    carries the per-knot hold weights and the anchor delivered quat.
    Knots outside the segment, and knots exactly at its bounds, keep
    the unheld slot bit-exactly: only w > 0 samples are rewritten.
    """
    start, end = float(window[0]), float(window[1])
    if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
        raise ValueError(f"hold segment {window!r} must satisfy start < end")
    t_knots = np.asarray(t_knots, float)
    pre_hold_sent = np.asarray(pre_hold_sent, float)
    if pre_hold_sent.shape != (len(t_knots), 3):
        raise ValueError(
            f"pre_hold_sent shape {pre_hold_sent.shape} does not match "
            f"{len(t_knots)} knot times")
    df_imu = delta_f(t_imu, gyro, axis_map, gauge, start)
    df_knots = df_imu[_sample_nearest(t_imu, t_knots)]
    pre_hold_psi = psi_f_from_sent(pre_hold_sent[:, 0], pre_hold_sent[:, 1],
                                   pre_hold_sent[:, 2])
    pre_hold_delivered = delivered_f(pre_hold_psi, df_knots)
    anchor_mask = (t_knots >= start) & (t_knots < min(start + 1.0, end))
    if not anchor_mask.any():
        raise ValueError(
            f"hold segment starting at {start:g}s has no path knots in "
            "its first second to anchor the frozen view on")
    anchor_q = _mat_to_quat_batch(pre_hold_delivered[anchor_mask])
    signs = np.sign(np.sum(anchor_q * anchor_q[0], axis=1))
    signs = np.where(signs == 0.0, 1.0, signs)
    anchor_q = O._normalise(
        (anchor_q * signs[:, None]).mean(axis=0, keepdims=True))[0]
    anchor_rot = quat_to_mat(anchor_q[None])[0]
    psi_hold = np.matmul(anchor_rot[None], np.transpose(df_knots, (0, 2, 1)))
    yaw_h, pitch_h, roll_h = sent_from_psi_f(psi_hold)
    slot_hold = quat_from_sent(yaw_h, pitch_h, roll_h)
    pre_hold_slot = quat_from_sent(pre_hold_sent[:, 0], pre_hold_sent[:, 1],
                                   pre_hold_sent[:, 2])
    weights = hold_weight(t_knots, start, end)
    slot = pre_hold_slot.copy()
    blend = weights > 0.0
    if blend.any():
        slot[blend] = _slerp(pre_hold_slot[blend], slot_hold[blend],
                             weights[blend])
    info = {"weights": weights, "anchor_delivered_quat": anchor_q,
            "anchor_mask": anchor_mask}
    return slot, info


def apply_hold_to_points(points, t_imu, gyro, axis_map, gauge: HoldGauge,
                         window: tuple[float, float]):
    """The hold applied to composed renderer points (ControlPoints).

    Points outside the segment (weight 0) are returned as the SAME
    objects, so a hold-off or out-of-segment render keeps its slots
    bit-identical; points inside are the unheld point with its
    yaw/pitch/roll replaced by the held slot's sent angles (fov and
    t untouched). The container type is preserved when it carries a
    coverage_taper attribute, so callers reading it after the hold see
    the same object shape compose() returned.

    Returns (new_points, info).
    """
    from steadycut.render.reframe import wrap_deg

    pts = list(points)
    t_knots = np.array([float(p.t) for p in pts], float)
    pre_hold_sent = np.array([[float(p.yaw), float(p.pitch), float(p.roll)]
                               for p in pts], float)
    slot, info = hold_slot_quats(t_knots, pre_hold_sent, t_imu, gyro,
                                 axis_map, gauge, window)
    yaw, pitch, roll = sent_from_quat(slot)
    yaw = np.asarray(wrap_deg(yaw), float)
    roll = np.asarray(wrap_deg(roll), float)
    out = list(pts)
    for i in np.flatnonzero(info["weights"] > 0.0):
        out[i] = replace(pts[i], yaw=float(yaw[i]), pitch=float(pitch[i]),
                         roll=float(roll[i]))
    if hasattr(points, "coverage_taper"):
        try:
            return type(points)(out, coverage_taper=points.coverage_taper), info
        except TypeError:
            pass
    return out, info


def imu_window_for_hold(source, profile, start: float, duration: float,
                        stamp_offset_ms: float):
    """(t, gyro) for the hold's scaled integration, on the path clock.

    Mirrors build_gyro_path's window and stamp shift exactly (the CLI
    builder call passes no clock drift, so the shift is the sync
    offset alone): stamps are relative to `start`, shifted by the
    offset, and masked to [start-15s, start+duration+15s] of context.
    The hold reads the same samples the path points were thinned
    from, so knot times land on this grid.
    """
    from steadycut.ingest.telemetry import read_telemetry

    imu = read_telemetry(str(source), profile=profile)
    t = (np.asarray(imu.time_s, float) - float(start)
         + float(stamp_offset_ms) / 1000.0)
    mask = (t >= -15) * (t <= float(duration) + 15)
    return t[mask], np.asarray(imu.gyro, float)[mask]
