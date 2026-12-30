"""Subject directions: crop pixel -> camera ray -> world direction.

Third-person tracking measures a subject in pixels (a tracker box centre
in a rendered crop) and reasons about it in directions, so the framing
controller never has to know which crop or render size produced the
measurement. Every conversion here NAMES its frame: a pixel is only
meaningful in the crop/view it was measured in, and a direction only in
the frame it is expressed in -- box and label projected in different
crop frames are different directions however close the pixels are.

Frames, all right-handed (right, up, forward) unless noted:

BODY    the camera frame `correction_axes` integrates in: gyro columns
        reordered (pitch, yaw, roll) by the camera's axis map. The
        stitched sphere is body-fixed, so a body direction is also the
        sphere direction the render slots address at a zero path.
WORLD   directions fixed when the body does not rotate: the body frame
        at attitude identity. `q_w` quaternions are BODY->WORLD. This
        spike integrates gyro only (see `body_attitudes`); a caller with
        a gravity-referenced attitude supplies the same q_w shape.
VIEW    the delivered frame's camera frame. A (yaw, pitch, roll) slot
        triple acts on body directions as R_z(roll) R_x(pitch)
        R_y(-yaw) -- MEASURED on real renders and documented in
        `orientation.to_euler_zxy`; `view_matrix` is that composition.

Yaw/pitch of a direction: pitch = asin(y), yaw = atan2(x, z): yaw 0 is
forward, positive toward right, pitch positive up. Yaw series are
unwrapped (`unwrap_deg_series`) before any interpolation, so a subject
crossing the +-180 seam takes the short way.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from steadycut.stabilization import orientation as _O
from steadycut.stabilization.vqf_level import quat_to_mat as _quat_to_mat


# --------------------------------------------------------------- directions
def yaw_pitch_to_dir(yaw_deg, pitch_deg):
    """(yaw, pitch) degrees -> unit direction(s) (..., 3)."""
    y, p = np.radians(np.asarray(yaw_deg, float)), np.radians(np.asarray(pitch_deg, float))
    y, p = np.broadcast_arrays(y, p)
    cp = np.cos(p)
    return np.stack([cp * np.sin(y), np.sin(p), cp * np.cos(y)], axis=-1)


def dir_to_yaw_pitch(dirs):
    """Unit direction(s) -> (yaw_deg in (-180, 180], pitch_deg)."""
    d = np.asarray(dirs, float)
    d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-300)
    yaw = np.degrees(np.arctan2(d[..., 0], d[..., 2]))
    pitch = np.degrees(np.arcsin(np.clip(d[..., 1], -1.0, 1.0)))
    return yaw, pitch


def unwrap_directions(yaw_deg, pitch_deg):
    """Unwrap a (yaw, pitch) series pair: yaw takes the short way across
    the seam, pitch (asin range, +-90) is already continuous."""
    from steadycut.render.reframe import unwrap_deg_series
    return unwrap_deg_series(yaw_deg), np.asarray(pitch_deg, float)


# --------------------------------------------------------- rectilinear rays
def _centre_basis(centre_yaw_deg, centre_pitch_deg):
    """Orthonormal (right, up, forward) basis around a centre direction."""
    z = yaw_pitch_to_dir(centre_yaw_deg, centre_pitch_deg)
    up_ref = np.array([0.0, 1.0, 0.0]) if abs(z[..., 1]) < 0.9 \
        else np.array([0.0, 0.0, 1.0])
    x = np.cross(np.broadcast_to(up_ref, z.shape), z)
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-300)
    y = np.cross(z, x)
    return x, y, z


def rectilinear_pixel_ray(px, py, width, height, hfov_deg,
                          centre_yaw_deg, centre_pitch_deg):
    """Pixel in a rectilinear crop -> BODY direction.

    The crop is a pinhole render of `hfov_deg` across its width, centred
    on the BODY direction (centre_yaw_deg, centre_pitch_deg) AT SAMPLE
    TIME (the crop frame the pixel was measured in -- naming it is the
    whole point). Pixel (width/2, height/2) is the optical centre, the
    same convention `testing.synthetic_check.project` measures renders
    with.
    """
    fpx = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    x, y, z = _centre_basis(centre_yaw_deg, centre_pitch_deg)
    local = (x * ((px - width / 2.0) / fpx)
             + y * (-(py - height / 2.0) / fpx) + z)
    return local / np.maximum(np.linalg.norm(local, axis=-1, keepdims=True), 1e-300)


def body_dir_to_rectilinear_pixel(dirs, width, height, hfov_deg,
                                  centre_yaw_deg, centre_pitch_deg):
    """BODY direction -> rectilinear crop pixel (inverse of the above).

    Returns (px, py, in_front): directions at/behind the centre plane
    project to NaN, never to a substituted-z pixel.
    """
    d = np.asarray(dirs, float)
    x, y, z = _centre_basis(centre_yaw_deg, centre_pitch_deg)
    fpx = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    cx = np.einsum("...i,...i->...", d, x)
    cy = np.einsum("...i,...i->...", d, y)
    cz = np.einsum("...i,...i->...", d, z)
    front = cz > 1e-9
    safe = np.where(front, cz, 1.0)
    px = np.where(front, width / 2.0 + (cx / safe) * fpx, np.nan)
    py = np.where(front, height / 2.0 - (cy / safe) * fpx, np.nan)
    return px, py, front


# ---------------------------------------------------------------- attitudes
def body_attitudes(time_s, gyro, axis_map, sync_offset_ms=0.0):
    """BODY->WORLD quaternions from gyro, at sync-shifted stamps.

    WORLD is the body frame at the FIRST IMU sample of the array passed
    in (identity attitude there), integrated gyro-only over the whole
    array -- no accelerometer levelling and no masking: the caller owns
    the window, so a world direction is only comparable between callers
    that integrate the same samples from the same identity start.
    `build_gyro_path` instead masks to the clip window +-15 s; passing
    that masked slice here would silently redefine WORLD.

    Reuses `correction_axes`' reordering and `orientation.integrate`
    (no parallel gyro stack): gyro columns (pitch, yaw, roll) by the
    camera's axis map, each multiplied by its measured sign, integrated
    in body axes. The signs are part of the attitude, not of a later
    correction: `correction_axes` can defer them onto its output rotvec
    because it only needs a relative rotation, but an absolute
    BODY->WORLD attitude integrated without them is the inverse path --
    on real X4 footage (all signs -1) that threw the predicted centre
    ~25 deg per sample through the ego whip at t~42.5 s while the
    label residual still looked fine (both sides shared the inverted
    attitude). Stamps shift by
    +sync_offset_ms/1000 exactly as `build_gyro_path` shifts them, so
    media time t reads the sample stamped t-offset in the raw stamps.
    Returns (shifted_stamps, q_w (N, 4) wxyz).
    """
    if axis_map is None:
        raise ValueError(
            "no measured axis map: subject coordinates need the camera "
            "registry's axis map, the same one correction_axes requires")
    t = np.asarray(time_s, float)
    g = np.asarray(gyro, float)
    body = g[:, [axis_map.pitch[0], axis_map.yaw[0], axis_map.roll[0]]] \
        * np.array([axis_map.pitch[1], axis_map.yaw[1],
                    axis_map.roll[1]], float)
    q_w = _O.integrate(t, body)
    return t + sync_offset_ms / 1000.0, q_w


def sample_attitude(t_stamps, q_w, t_query):
    """Slerp attitude at media time(s) `t_query` on shifted stamps.

    Clamps outside the stamp range (a crop at the clip edge holds the
    nearest attitude rather than extrapolating a spin).
    """
    t = np.asarray(t_stamps, float)
    q = _O._normalise(np.asarray(q_w, float))
    tq = np.asarray(t_query, float)
    scalar = tq.ndim == 0
    flat = np.atleast_1d(tq)
    idx = np.clip(np.searchsorted(t, flat), 1, len(t) - 1)
    t0, t1 = t[idx - 1], t[idx]
    alpha = np.clip((flat - t0) / np.maximum(t1 - t0, 1e-300), 0.0, 1.0)
    out = np.array([_O._slerp_step(q[a], q[b], float(w))
                    for a, b, w in zip(idx - 1, idx, alpha)])
    return out[0] if scalar else out.reshape(tq.shape + (4,))


def _rotate(q_w, dirs, inverse=False):
    q = np.asarray(q_w, float)
    if inverse:
        q = _O._conj(q)
    R = _quat_to_mat(q)
    d = np.asarray(dirs, float)
    if R.ndim == 2:
        return R @ d if d.ndim == 1 else d @ R.T
    if d.ndim == 1:                      # batch q, single dir
        return np.einsum("nij,j->ni", R, d)
    return np.einsum("nij,nj->ni", R, d)


def body_dir_to_world_dir(dirs_body, q_w):
    """BODY direction(s) -> WORLD direction(s) under q_w (BODY->WORLD)."""
    return _rotate(q_w, dirs_body)


def world_to_body_dir(dirs_world, q_w):
    """WORLD direction(s) -> BODY direction(s): the render-time inverse."""
    return _rotate(q_w, dirs_world, inverse=True)


# --------------------------------------------------------------------- view
def view_matrix(yaw_deg, pitch_deg, roll_deg):
    """Measured v360 slot composition R_z(roll) R_x(pitch) R_y(-yaw).

    Explicit matrices, no library Euler helpers (the order/signs are the
    measured ones in `orientation.to_euler_zxy`, not a reading of the
    filter source).
    """
    y, p, r = np.radians(np.broadcast_arrays(
        -np.asarray(yaw_deg, float), np.asarray(pitch_deg, float),
        np.asarray(roll_deg, float)))
    cy, sy = np.cos(y), np.sin(y)
    cp, sp = np.cos(p), np.sin(p)
    cr, sr = np.cos(r), np.sin(r)
    z, o = np.zeros_like(y), np.ones_like(y)
    ry = np.stack([np.stack([cy, z, sy], -1), np.stack([z, o, z], -1),
                   np.stack([-sy, z, cy], -1)], -2)
    rx = np.stack([np.stack([o, z, z], -1), np.stack([z, cp, -sp], -1),
                   np.stack([z, sp, cp], -1)], -2)
    rz = np.stack([np.stack([cr, -sr, z], -1), np.stack([sr, cr, z], -1),
                   np.stack([z, z, o], -1)], -2)
    return rz @ rx @ ry


def body_dir_to_cam_dir(dirs_body, yaw_deg, pitch_deg, roll_deg):
    """BODY (sphere) direction -> VIEW direction under render slots."""
    m = view_matrix(yaw_deg, pitch_deg, roll_deg)
    d = np.asarray(dirs_body, float)
    if m.ndim == 3 and d.ndim == 1:
        return m @ d
    if m.ndim == 2:
        return d @ m.T
    return np.einsum("nij,nj->ni", m, d)


def cam_ray_to_body_dir(ray_cam, yaw_deg, pitch_deg, roll_deg):
    """VIEW ray -> BODY direction: undo the slot composition above."""
    m = view_matrix(yaw_deg, pitch_deg, roll_deg)
    d = np.asarray(ray_cam, float)
    if m.ndim == 3 and d.ndim == 1:
        return m.T @ d
    if m.ndim == 2:
        return d @ m
    return np.einsum("nji,nj->ni", m, d)


# ------------------------------------------------------- coverage taper
# The absolute aim replaces the base slots inside coverage; without a
# taper that replacement is a one-frame rotation step at each edge
# (a first anchor 114 deg off the base view steps 114 deg in one
# frame). The taper blends the two ROTATIONS (never Euler slots,
# whose interpolation is path-dependent near the poles and the seam)
# over a window ENDING at the coverage start, so the aim is exact
# from c0 on, mirrored at the exit c1. The window length bounds the
# blend rate: at the smoothstep peak slope (1.5/T of the edge angle
# per second) and T = delta / 240 deg/s, the per-frame step at
# 59.94 fps stays near 6 deg for any edge angle; the 0.3 s floor
# keeps small-angle edges from becoming a visible snap either.
COVERAGE_TAPER_RATE_DEG_S = 240.0
COVERAGE_TAPER_MIN_S = 0.3
COVERAGE_TAPER_MAX_S = 1.0


class AimComposedPath(list):
    """Control points from `apply_absolute_aim`, plus their taper.

    A list subclass so every consumer keeps seeing ordinary points
    (indexing, iteration, equality against list fixtures) while
    compose() callers can read `coverage_taper`: a dict with the
    per-edge window lengths and edge angles the blend used, or None
    when no coverage was applied. `tapered` is True only when at
    least one point was actually blended.
    """

    def __init__(self, pts=(), coverage_taper=None):
        super().__init__(pts)
        self.coverage_taper = coverage_taper


def edge_taper_s(delta_deg):
    """Coverage-edge taper window (s) for an edge axis angle (deg)."""
    scaled = abs(float(delta_deg)) / COVERAGE_TAPER_RATE_DEG_S
    return float(min(COVERAGE_TAPER_MAX_S,
                     max(COVERAGE_TAPER_MIN_S, scaled)))


def smoothstep01(u):
    """Smoothstep ramp on [0, 1]: 0 at 0, 1 at 1, zero slope at both."""
    u = float(min(1.0, max(0.0, u)))
    return u * u * (3.0 - 2.0 * u)


def coverage_taper_weight(t, coverage, taper):
    """Aim weight w(t) of the coverage taper at time `t`.

    1 inside `coverage` (c0, c1) on the points clock, 0 outside the
    taper windows, smoothstep over [c0 - entry_s, c0] ENDING at the
    coverage start and mirrored over [c1, c1 + exit_s] at the exit.
    `taper=None` is the hard step (weight 1 inside, 0 outside) and
    `coverage=None` means every point is covered (weight 1).
    """
    if coverage is None:
        return 1.0
    c0, c1 = float(coverage[0]), float(coverage[1])
    if c0 <= t <= c1:
        return 1.0
    if taper is None:
        return 0.0
    entry_s, exit_s = (float(taper[0]), float(taper[1]))
    if entry_s > 0 and c0 - entry_s <= t < c0:
        return smoothstep01((t - (c0 - entry_s)) / entry_s)
    if exit_s > 0 and c1 < t <= c1 + exit_s:
        return 1.0 - smoothstep01((t - c1) / exit_s)
    return 0.0


def _slot_quat(yaw_deg, pitch_deg, roll_deg):
    """Slot triples -> quaternions: Rz(roll) Rx(pitch) Ry(-yaw).

    The same composition `view_matrix` builds as a matrix, so a
    triple and its quaternion are interchangeable spellings of one
    rotation (pinned in test_subject_coords against view_matrix).
    """
    y, p, r = (np.radians(np.asarray(v, float))
               for v in (yaw_deg, pitch_deg, roll_deg))
    z = np.zeros_like(y)
    q_y = _O.from_rotvec(np.stack([z, -y, z], axis=-1))
    q_x = _O.from_rotvec(np.stack([p, z, z], axis=-1))
    q_z = _O.from_rotvec(np.stack([z, z, r], axis=-1))
    return _O._normalise(_O._mul(_O._mul(q_z, q_x), q_y))


def _quat_angle_deg(q_a, q_b):
    """Shortest axis angle (deg) between two rotations."""
    dot = abs(float(np.dot(_O._normalise(np.asarray(q_a, float)),
                           _O._normalise(np.asarray(q_b, float)))))
    return float(np.degrees(2.0 * np.arccos(min(1.0, dot))))


def _slerp_shortest(q_from, q_to, alpha):
    """Slerp along the short arc (quaternion sign canonicalised)."""
    q_from = _O._normalise(np.asarray(q_from, float))
    q_to = _O._normalise(np.asarray(q_to, float))
    if float(np.dot(q_from, q_to)) < 0.0:
        q_to = -q_to
    return _O._slerp_step(q_from, q_to, float(alpha))


def _aim_quat_at(tq, ts, yaw_u, pitch_u, t_stamps, q_w,
                 gravity_up_world=None, gravity_body_transform=None):
    """Aim rotations at query times `tq` on the stamps clock.

    Anchors interpolate with np.interp semantics, so a query outside
    the anchor span clamps to the nearest end anchor -- the taper
    windows rely on exactly that clamped target. With a gravity-up
    vector the same tilt construction as the covered branch of
    `apply_absolute_aim` is applied (Rz of the projected-up tilt on
    top of the composed aim), so a window point blends toward the
    gravity-levelled aim the covered points carry.
    """
    tq = np.atleast_1d(np.asarray(tq, float))
    ay = np.interp(tq, ts, yaw_u)
    ap = np.interp(tq, ts, pitch_u)
    z = np.zeros_like(ay)
    q_y = _O.from_rotvec(np.column_stack([z, -np.radians(ay), z]))
    q_x = _O.from_rotvec(np.column_stack([np.radians(ap), z, z]))
    q_att = sample_attitude(t_stamps, q_w, tq)
    q_m = _O._mul(_O._mul(q_x, q_y), q_att)
    if gravity_up_world is None:
        return _O._normalise(q_m)
    y2, pb, rb = _O.to_euler_zxy(q_m).T
    up_w = np.asarray(gravity_up_world, float)
    up_w = up_w / np.maximum(np.linalg.norm(up_w), 1e-300)
    r_w2b = np.transpose(_quat_to_mat(q_att), (0, 2, 1))
    ub = np.einsum("nij,j->ni", r_w2b, up_w)
    if gravity_body_transform is not None:
        ub = ub * np.asarray(gravity_body_transform, float)
    u = np.einsum("nij,nj->ni", view_matrix(-y2, pb, rb), ub)
    delta = np.degrees(np.arctan2(u[:, 0], u[:, 1]))
    q_z = _O.from_rotvec(np.column_stack(
        [z, z, np.radians(delta)]))
    return _O._normalise(_O._mul(q_z, q_m))


def _apply_coverage_taper(pts, out, covered, ts, yaw_u, pitch_u,
                          t_stamps, q_w, time_offset,
                          gravity_up_world, gravity_body_transform):
    """Blend base->aim rotations in the windows outside coverage.

    `out` already carries the exact aim at the covered indices.
    Entry points in [c0 - T_in, c0) get slerp(R_base, R_aim, w) with
    w rising smoothstep to 1 AT c0 (the aim rotation at c0 is the
    clamped first anchor either way, so the blend lands exactly on
    the covered composition); exit points mirror it over
    (c1, c1 + T_out]. Each T derives from the axis angle between
    base and aim AT that edge (base interpolated between its knots
    at the edge time). Points at w = 0 keep their original objects,
    bit-identical. Returns (out, taper dict).
    """
    from steadycut.render.reframe import unwrap_deg_series

    c0 = float(ts[0]) - time_offset
    c1 = float(ts[-1]) - time_offset
    coverage = (c0, c1)
    base_q = _slot_quat([p.yaw for p in pts], [p.pitch for p in pts],
                        [p.roll for p in pts])
    order = np.argsort([p.t for p in pts], kind="stable")
    sorted_t = np.array([pts[i].t for i in order], float)
    sorted_q = base_q[order]

    def base_at(t):
        if t <= sorted_t[0]:
            return sorted_q[0]
        if t >= sorted_t[-1]:
            return sorted_q[-1]
        j = int(np.clip(np.searchsorted(sorted_t, t), 1, len(sorted_t) - 1))
        t0, t1 = sorted_t[j - 1], sorted_t[j]
        alpha = ((t - t0) / (t1 - t0)) if t1 > t0 else 0.0
        return _slerp_shortest(sorted_q[j - 1], sorted_q[j], alpha)

    aim_args = (ts, yaw_u, pitch_u, t_stamps, q_w,
                gravity_up_world, gravity_body_transform)
    delta_in = _quat_angle_deg(
        base_at(c0), _aim_quat_at([ts[0]], *aim_args)[0])
    delta_out = _quat_angle_deg(
        base_at(c1), _aim_quat_at([ts[-1]], *aim_args)[0])
    taper = (edge_taper_s(delta_in), edge_taper_s(delta_out))
    info = {"entry_s": taper[0], "exit_s": taper[1],
            "entry_delta_deg": delta_in, "exit_delta_deg": delta_out,
            "tapered": False}
    covered_set = set(covered)
    sides = (
        [i for i, p in enumerate(pts)
         if i not in covered_set and c0 - taper[0] <= p.t < c0],
        [i for i, p in enumerate(pts)
         if i not in covered_set and c1 < p.t <= c1 + taper[1]],
    )
    seeds = ((out[covered[0]].yaw, out[covered[0]].roll),
             (out[covered[-1]].yaw, out[covered[-1]].roll))
    for side, idxs in enumerate(sides):
        if not idxs:
            continue
        tq = np.array([pts[i].t + time_offset for i in idxs], float)
        aim_q = _aim_quat_at(tq, *aim_args)
        triples = []
        for k, i in enumerate(idxs):
            w = coverage_taper_weight(float(pts[i].t), coverage, taper)
            if w <= 0.0:
                continue
            q = _slerp_shortest(base_q[i], aim_q[k], w)
            y2, pb, rb = _O.to_euler_zxy(q)
            triples.append((i, float(-y2), float(pb), float(rb)))
        if not triples:
            continue
        info["tapered"] = True
        # Unwrap against the covered series: the entry window aligns
        # to the first covered point (seed appended, then dropped),
        # the exit window starts from the last covered point (seed
        # prepended, then dropped). Covered values are untouched.
        for col in (1, 3):
            vals = [t[col] for t in triples]
            seed = seeds[side][0 if col == 1 else 1]
            joined = (vals + [seed] if side == 0 else [seed] + vals)
            unwrapped = unwrap_deg_series(joined)
            fixed = unwrapped[:-1] if side == 0 else unwrapped[1:]
            triples = [t[:col] + (float(v),) + t[col + 1:]
                       for t, v in zip(triples, fixed)]
        for i, y, p, r in triples:
            out[i] = dataclasses.replace(out[i], yaw=y, pitch=p, roll=r)
    return out, info


# ------------------------------------------------------------- absolute aim
def aim_track_world_to_body(anchors, t_stamps, q_w):
    """World aim anchors [(t, yaw_deg, pitch_deg)] -> BODY slot anchors.

    Each anchor converts at its own media time (the attitude AT THE
    ANCHOR, not a window constant); the resulting yaw series is
    unwrapped so seam-crossing aims interpolate the short way.

    This is an anchor-instant conversion only: interpolating these BODY
    anchors and adding a base-path delta double-counts whatever shake
    the anchor instants sampled. Slot composition is
    `apply_absolute_aim`'s per-point conversion.
    """
    anchors = sorted(anchors, key=lambda a: a[0])
    ts = np.array([a[0] for a in anchors], float)
    dirs_w = yaw_pitch_to_dir([a[1] for a in anchors], [a[2] for a in anchors])
    dirs_b = world_to_body_dir(dirs_w, sample_attitude(t_stamps, q_w, ts))
    yaw_b, pitch_b = dir_to_yaw_pitch(dirs_b)
    yaw_b, _ = unwrap_directions(yaw_b, pitch_b)
    return [(float(t), float(y), float(p))
            for t, y, p in zip(ts, yaw_b, pitch_b)]


def apply_absolute_aim(pts, world_anchors, t_stamps, q_w, time_offset=0.0,
                       gravity_up_world=None, gravity_body_transform=None):
    """Absolute aim override: full per-point rotation composition.

    Returns (new_pts, covered_indices): the indices this call replaced,
    so callers apply exactly one coverage definition (the `p.t +
    time_offset` test here) everywhere a covered point is treated
    specially -- no second span test on the pts clock to disagree by
    an ulp at the edges.

    `world_anchors` are (t, yaw_deg, pitch_deg) in WORLD frame (see
    `body_attitudes` for what WORLD is); anchor times and `t_stamps`
    share a clock, and each point's query time is `p.t + time_offset`
    (the pts clock may be clip-relative while stamps are absolute).

    Composition, chosen over converting anchors through a smoothed
    attitude and adding the base path's HF delta back: the world aim is
    interpolated between anchors (the subject's own motion, the only
    thing sparse anchors can know) and the FULL target rotation is
    composed at each covered point. The target is the world->view
    rotation `V(aim_yaw, aim_pitch, roll 0 in WORLD)`, i.e.
    `view_matrix(aim_yaw, aim_pitch, 0)`: it maps the aim direction to
    view forward and world up to view up, so the delivered horizon is
    level in WORLD at every aim yaw. The slots are the decomposition
    (measured v360 order, `orientation.to_euler_zxy`) of
    `V @ R_BODY_TO_WORLD(t)`, with `R_BODY_TO_WORLD` the raw gyro
    attitude at that point -- yaw, pitch AND roll all come from the raw
    attitude here. That matters off-axis: the base roll slot compensates
    body roll about body forward only, so keeping it while replacing
    yaw/pitch leaves body pitch shake as rotation about the view axis
    once the aim is off body forward (horizon tilt nothing removes,
    invisible to a centre-direction check). There is no HF delta to
    recover, so no assumption about what base yaw/pitch mean is needed:
    that assumption was false anyway outside the legacy path, where
    under the travel-holder policies (`pitch_tau_s` set) base pitch is
    a world-frame correction of tens of degrees, not
    `framing_pitch + HF`. Base yaw/pitch/roll inside coverage are
    simply replaced, on every path; the FOV slot is never touched.

    Levelling: WORLD is gyro-only (identity at the first IMU sample,
    `body_attitudes`), so roll 0 in WORLD is gravity-level only if
    that first sample was level. In CLI order both levellers run in
    the path builder BEFORE this override and are replaced by it
    inside coverage (the cert records the coverage there): covered
    yaw/pitch/roll come from the composition below and never read the
    base roll, so a base-path shift applied earlier cannot leak into
    coverage, where it would rotate the horizon about the VIEW axis.

    When `gravity_up_world` is given (gravity-up as a unit vector in
    WORLD coordinates), each covered point additionally gets its own
    gravity tilt added to the roll slot: the tilt of the projected
    gravity-up in the composed view, `atan2(u_x, u_y)` with
    `u = V(slot) @ T @ R_WORLD_TO_BODY(t) @ gravity_up_world`, where
    `T` is `gravity_body_transform`, a signed diagonal applied per
    point in the BODY frame (identity when omitted, for callers whose
    up is already expressed in the render/sphere frame).
    `gravity_up_world` is otherwise in the tracker WORLD frame (the
    frame `q_w` integrates in), and the sphere frame the render
    composes slots in differs from the tracker frame by that fixed
    per-point transform -- a 180-degree flip about the pitch axis
    for the X4 axis map -- which cannot be moved into a constant
    WORLD vector because it does not commute with the per-point
    attitude. The CLI track helper supplies both (see
    `steadycut._gravity_body_transform`). Roll about the view axis
    does not move the view centre, so the aim anchors are unchanged,
    and the delivered horizon inside coverage is level in GRAVITY
    at every aim yaw and pitch -- not merely level in WORLD. (With
    no gravity vector the composition is WORLD-level only, and a
    mount roll at the first sample remains inside coverage.)
    Outside the taper windows the static shift applies unchanged.

    Outside the taper windows below the base point passes through
    unchanged (the POV path).

    Coverage taper: replacing the base at c0/c1 outright steps the
    delivered rotation by the full base->aim angle in one frame, so
    points just OUTSIDE coverage blend the two rotations instead --
    slerp(R_base(t), R_aim(t), w(t)) with w a smoothstep over
    [c0 - T, c0] ENDING at the coverage start (the aim target there
    is the clamped first anchor, identical to the covered aim at c0,
    so coverage is exact from c0 on), mirrored over [c1, c1 + T] at
    the exit. Each edge's T = clamp(delta / 240 deg/s, 0.3, 1.0) s
    with delta the axis angle base->aim at that edge; the returned
    points carry it as `coverage_taper`. Covered points are composed
    exactly as before, taper windows aside.

    Covered yaw and roll are unwrapped along the point series so
    a seam-crossing aim interpolates the short way in the render.
    """
    if not world_anchors:
        return AimComposedPath(pts), []
    anchors = sorted(world_anchors, key=lambda a: a[0])
    ts = np.array([a[0] for a in anchors], float)
    yaw_u, pitch_u = unwrap_directions([a[1] for a in anchors],
                                       [a[2] for a in anchors])
    covered = [i for i, p in enumerate(pts)
               if ts[0] <= p.t + time_offset <= ts[-1]]
    if not covered:
        return AimComposedPath(pts), []
    tq = np.array([pts[i].t + time_offset for i in covered])
    ay = np.interp(tq, ts, yaw_u)
    ap = np.interp(tq, ts, pitch_u)
    # V = Rz(0) Rx(ap) Ry(-ay) as a quaternion (Hamilton order matches
    # view_matrix's matrix order); slot rotation = V @ R_BODY_TO_WORLD.
    z = np.zeros_like(ay)
    q_y = _O.from_rotvec(np.column_stack(
        [z, -np.radians(ay), z]))
    q_x = _O.from_rotvec(np.column_stack(
        [np.radians(ap), z, z]))
    q_m = _O._mul(_O._mul(q_x, q_y),
                  sample_attitude(t_stamps, q_w, tq))
    y2, pitch_b, roll_b = _O.to_euler_zxy(q_m).T
    yaw_b, _ = unwrap_directions(-y2, pitch_b)
    from steadycut.render.reframe import unwrap_deg_series
    roll_b = unwrap_deg_series(roll_b)
    if gravity_up_world is not None:
        up_w = np.asarray(gravity_up_world, float)
        up_w = up_w / np.maximum(np.linalg.norm(up_w), 1e-300)
        # Gravity-up in VIEW per covered point: composed view slots
        # acting on WORLD->BODY(t) applied to the world vector.
        r_w2b = np.transpose(_quat_to_mat(sample_attitude(
            t_stamps, q_w, tq)), (0, 2, 1))
        ub = np.einsum("nij,j->ni", r_w2b, up_w)
        if gravity_body_transform is not None:
            ub = ub * np.asarray(gravity_body_transform, float)
        u = np.einsum("nij,nj->ni", view_matrix(yaw_b, pitch_b, roll_b),
                      ub)
        roll_b = unwrap_deg_series(
            roll_b + np.degrees(np.arctan2(u[:, 0], u[:, 1])))
    out = list(pts)
    for i, y, p, r in zip(covered, yaw_b, pitch_b, roll_b):
        out[i] = dataclasses.replace(out[i], yaw=float(y), pitch=float(p),
                                     roll=float(r))
    out, taper_info = _apply_coverage_taper(
        pts, out, covered, ts, yaw_u, pitch_u, t_stamps, q_w,
        time_offset, gravity_up_world, gravity_body_transform)
    return AimComposedPath(out, coverage_taper=taper_info), covered


def predicted_up_series(query_t, t_stamps, q_w, up_w, gravity_body_transform):
    """Slot-predicted gravity up in SPHERE coords at query times.

    The same per-point construction apply_absolute_aim's gravity
    branch levels against: u_body = T @ R_WORLD_TO_BODY(t) @ up_w.
    Query times live on the t_stamps clock (absolute media). Returns
    unit vectors (N, 3). This is the reference the pixel horizon
    lock measures sphere content against -- it cannot be recovered
    from the slots alone: levelling fixes only the delivered tilt
    (one constraint), while at excursion pitch the predicted up
    delivers u = (0, u_y~0.27, u_z~-0.96), a full vector the slot
    triple does not determine.

    `gravity_body_transform` (T, the signed diagonal from tracker
    BODY to the render-sphere BODY frame, `steadycut._gravity_body_transform`
    in the CLI) is required, with no default, and None is refused.
    A caller whose up is already in the sphere frame passes the
    identity diagonal explicitly.
    """
    if gravity_body_transform is None:
        raise ValueError(
            "predicted_up_series needs gravity_body_transform (the "
            "tracker-BODY to sphere-BODY signed diagonal): the "
            "sphere-frame up must not silently default to the "
            "tracker frame; pass the identity diagonal explicitly "
            "for an up already expressed in the sphere frame")
    r_w2b = np.transpose(_quat_to_mat(sample_attitude(
        t_stamps, q_w, np.asarray(query_t, float))), (0, 2, 1))
    up = np.asarray(up_w, float)
    up = up / np.maximum(np.linalg.norm(up), 1e-300)
    ub = np.einsum("nij,j->ni", r_w2b, up)
    ub = ub * np.asarray(gravity_body_transform, float)
    return ub / np.maximum(np.linalg.norm(ub, axis=1, keepdims=True), 1e-300)


# Edge taper for the horizon-lock coverage mask (seconds, applied
# INSIDE the coverage interval and past the first/last gated fit):
# long enough to avoid a roll step at the seam, short next to the
# ~0.8 s median window that shapes the correction itself.
HORIZON_EDGE_TAPER_S = 0.5

# Amplification cap on the horizon-lock roll increment (deg): the
# delivered tilt change one point's correction may make. The
# sphere-frame offset being projected is only a few degrees, but at
# excursion pitch the predicted up sits at u_y ~ 0.27 in view coords
# (vs ~0.85 level), so atan2(u_x, u_y) amplifies it ~3x into the
# delivered frame: a ~5 deg sphere offset banks the frame >20 deg
# while the gyro-levelled frame was already correct to ~0 deg at
# the centre. Capping the DELIVERED change at 5 deg -- the same
# tolerance the level spans are held to -- bounds that amplification
# without touching the sphere-frame measurement or its smoothing.
MAX_HORIZON_TILT_CHANGE_DEG = 5.0


def _delivered_tilt_deg(rv_deg, n_pred, view):
    """Delivered tilt (deg) of exp(rv) @ n_pred under `view`, or None
    when the rotated up lands at/below the view plane (u_y <= 0.05)."""
    q = _O.from_rotvec(np.radians(np.asarray(rv_deg, float)).reshape(1, 3))
    u = view @ (_quat_to_mat(q)[0] @ n_pred)
    if u[1] <= 0.05:
        return None
    return float(np.degrees(np.arctan2(u[0], u[1])))


def _cap_horizon_rv(rv_deg, n_pred, view, cap_deg):
    """Scale `rv_deg` down so its delivered tilt is exactly +/-cap.

    Returns (scaled_rv, tilt) with |tilt| <= cap_deg, or (None, tilt)
    when the point must be skipped: the full correction lands at/below
    the view plane, or the predicted up ALONE already tilts past the
    cap on the same side (scaling the rotvec toward zero tends to the
    predicted tilt, which no scale can bring inside the cap, so the
    honest answer is no correction at this point). Bisection keeps
    the sign: the scale stays in [0, 1] and the tilt moves
    monotonically from the predicted tilt toward the full tilt.
    """
    rv_deg = np.asarray(rv_deg, float)
    full = _delivered_tilt_deg(rv_deg, n_pred, view)
    if full is None:
        return None, None
    if abs(full) <= cap_deg:
        return rv_deg, full
    target = float(np.copysign(cap_deg, full))
    base = _delivered_tilt_deg(np.zeros(3), n_pred, view)
    if base is None or (base - target) * (full - target) > 0.0:
        return None, base
    lo, hi = 0.0, 1.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        tilt = _delivered_tilt_deg(rv_deg * mid, n_pred, view)
        if tilt is None:
            hi = mid
            continue
        if (tilt - target) * (base - target) < 0.0:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-12:
            break
    scaled = rv_deg * lo
    return scaled, _delivered_tilt_deg(scaled, n_pred, view)


def _horizon_weight(t, coverage, corr_t, taper_s):
    """Correction weight in [0, 1] for one point time.

    Zero outside `coverage` (the absolute-aim interval on the pts
    clock; None = all points covered, direct-call compatibility),
    ramping linearly over `taper_s` inside each coverage edge.
    Past the first/last correction sample the weight decays
    linearly to zero over `taper_s` instead of holding the end
    rotvec: beyond the gated fits there is no measurement, so the
    honest correction there is none.
    """
    w = 1.0
    if coverage is not None:
        lo, hi = float(coverage[0]), float(coverage[1])
        if t < lo or t > hi:
            return 0.0
        if taper_s > 0:
            w = min(w, (t - lo) / taper_s, (hi - t) / taper_s, 1.0)
    if len(corr_t):
        if t < corr_t[0]:
            w = min(w, max(0.0, 1.0 - (corr_t[0] - t) / taper_s)
                    if taper_s > 0 else 0.0)
        elif t > corr_t[-1]:
            w = min(w, max(0.0, 1.0 - (t - corr_t[-1]) / taper_s)
                    if taper_s > 0 else 0.0)
    return max(0.0, min(1.0, w))


def apply_horizon_correction(pts, corr_t, corr_rv_deg, pred_t=None,
                             pred_dirs=None, coverage=None,
                             taper_s=HORIZON_EDGE_TAPER_S):
    """Pixel horizon-lock: level the FITTED sphere up, per point.

    `corr_t`/`corr_rv_deg` are the smoothed sphere-frame correction
    series from render.horizon_lock.build_correction: at time t the
    rotvec (deg, sphere/body frame) rotates the slot-predicted up to
    the pixel-fitted up. `pred_t`/`pred_dirs` are the predicted-up
    series (predicted_up_series, pts clock). `coverage` is the
    absolute-aim interval (first, last) on the pts clock: the
    correction applies ONLY inside it, tapered to zero over
    `taper_s` inside each edge, and decays to zero over `taper_s`
    past the first/last gated fit instead of holding the end value
    (see _horizon_weight). Points at zero weight -- outside
    coverage chief among them -- are returned as the SAME objects,
    bit-identical: only covered points whose projection lands off
    vertical are replaced. `coverage=None` means every point is
    covered (the serving path always passes an interval; the
    measure entry degrades to no correction without one). An
    empty/all-zero correction -- or no predicted-up series --
    returns the points unchanged, bit for bit: the degrade path is
    the uncorrected render.

    Projection, per point: n_corr = exp(rv(t)) @ n_pred(t); its
    delivered tilt under the CURRENT slot is atan2(u_x, u_y),
    u = view_matrix(slot) @ n_corr, and the roll slot is incremented
    by that tilt -- Rz(roll) rotates the delivered (u_x, u_y) by
    -roll in atan2-from-up terms, the same sign apply_absolute_aim's
    gravity branch uses (roll_b += atan2(u_x, u_y)) -- so the
    corrected up lands vertical and nothing else moves (aim centre
    unchanged). The 1/u_y amplification at excursion pitch happens
    here, in the projection; the smoothed rotvec being projected
    was shaped in the sphere frame, never in delivered tilt. The
    roll increment is therefore capped at
    MAX_HORIZON_TILT_CHANGE_DEG of delivered tilt: when the full
    correction would deliver more, the rotvec is scaled down (never
    sign-flipped) until it delivers exactly the cap
    (_cap_horizon_rv). Points whose corrected up would land
    at/below the view plane (u_y <= 0.05, slot pitch near the pole)
    are left uncorrected rather than flipped: degrade per point,
    never worse.
    """
    if corr_t is None or corr_rv_deg is None or len(corr_t) == 0:
        return list(pts)
    if pred_t is None or pred_dirs is None or len(pred_t) == 0:
        return list(pts)
    ct = np.asarray(corr_t, float)
    crv = np.asarray(corr_rv_deg, float)
    if crv.ndim == 1:
        crv = crv.reshape(1, 3)
    if not np.any(crv):
        return list(pts)
    pt_t = np.asarray(pred_t, float)
    pt_d = np.asarray(pred_dirs, float)
    from steadycut.render.reframe import unwrap_deg_series
    out = list(pts)
    changed = []
    for i, p in enumerate(out):
        w = _horizon_weight(float(p.t), coverage, ct, float(taper_s))
        if w <= 0.0:
            continue
        rv = np.array([np.interp(p.t, ct, crv[:, k]) for k in range(3)]) * w
        if not np.any(rv):
            continue
        n_pred = np.array([np.interp(p.t, pt_t, pt_d[:, k])
                           for k in range(3)])
        nn = np.linalg.norm(n_pred)
        if nn < 1e-12:
            continue
        n_pred = n_pred / nn
        view = view_matrix(p.yaw, p.pitch, p.roll)
        _rv, delta = _cap_horizon_rv(rv, n_pred, view,
                                     MAX_HORIZON_TILT_CHANGE_DEG)
        if delta is None or delta == 0.0:
            continue
        out[i] = dataclasses.replace(out[i], roll=float(p.roll) + delta)
        changed.append(i)
    if not changed:
        return list(pts)
    # Unwrap along the whole roll series so a corrected roll stays
    # continuous with its neighbours, then write back ONLY the
    # changed points: untouched points (outside coverage, zero
    # weight, skipped projections) keep their original objects and
    # rolls bit-identical.
    rolls = unwrap_deg_series([p.roll for p in out])
    for i in changed:
        out[i] = dataclasses.replace(out[i], roll=float(rolls[i]))
    return out
