"""T1b: subject coordinates + absolute aim (known-answer stack test).

The gate (plan T1b): a synthetic marker at a known WORLD direction,
rendered through the real reframe path, sits at the output CENTRE
within 0.5 deg in every judged frame (the aim-visible assertion) and
is recovered within 0.5 deg. The centre assertion is the one that can
see the aim at all: recovery alone inverts whatever slots rendered
the frame, so it passes identically with the aim disabled. The no-aim
render is therefore judged too and must MISS the centre.

The source frames are generated from an INDEPENDENT ground-truth
attitude (an explicit RotY in this file), while recovery goes through
subject_coords' IMU integration + sync-offset sampling -- so a wrong
axis, sign, or offset in the module cannot cancel against itself.
The control (offset dropped on recovery) must exceed the gate.

Ground truth includes real gyro shake: a 10 dps pan plus a 3 Hz /
3 deg yaw shake in the IMU itself. Aim anchors here are only the two
clip ends, so per-point composition -- not anchor-instant shake --
has to carry the shake.

Roll is judged separately, because a centre-direction check cannot
see rotation about the view axis: with body pitch/roll shake in the
gyro and the aim off-axis, the delivered horizon (world up projected
into the view) must stay level in WORLD within 0.5 deg peak-to-peak
at every aim yaw (see test_absolute_aim_horizon_level_off_axis).
"""
import dataclasses
import json
import subprocess

import cv2
import numpy as np
import pytest

from steadycut.ingest.telemetry import Telemetry
from steadycut.render.reframe import ControlPoint, unwrap_deg_series

W_YAW, W_PITCH = 15.0, 5.0          # known world direction of the marker
PAN_DPS = 10.0                      # ground-truth pan about body up
SHAKE_DEG = 3.0                     # yaw shake amplitude in the gyro
SHAKE_HZ = 3.0
OFFSET_MS = 50.0                    # render sync offset (stamp shift)
FPS, DUR, NFRAMES = 30, 3.0, 90


def _theta(t):
    """GT body yaw angle (deg) at media time t: pan + shake.

    IMU stamps are shifted by +OFFSET (build_gyro_path convention), so
    media time t sees the attitude integrated up to stamp t-OFFSET;
    the first IMU sample is at -0.5 s (telemetry pre-roll).
    """
    rel = (t - OFFSET_MS / 1000.0) + 0.5
    return PAN_DPS * rel + SHAKE_DEG * np.sin(2 * np.pi * SHAKE_HZ * rel)


def _rot_y(deg):
    """Rotation about body up (y) in (right, up, forward): yaw += deg."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _gt_body_dir(t):
    """Marker direction in BODY frame at media time t (ground truth)."""
    from steadycut.framing.subject_coords import yaw_pitch_to_dir
    return _rot_y(-_theta(t)) @ yaw_pitch_to_dir(W_YAW, W_PITCH)


def _telemetry():
    hz = 1000.0
    t = -0.5 + np.arange(int((DUR + 1.0) * hz)) / hz
    gyro = np.zeros((len(t), 3))
    # raw yaw column (AXIS yaw=(1,-1)): the sign is applied here so the
    # column carries what a raw sensor would -- body yaw rate is
    # sign * raw, and body_attitudes applies the sign. Pan + analytic
    # shake derivative, so the shake is in the attitude build_gyro_path
    # integrates, not merely added to rendered slots afterwards
    from steadycut.testing.synthetic_profile import AXIS
    gyro[:, 1] = AXIS.yaw[1] * (
        PAN_DPS + SHAKE_DEG * 2 * np.pi * SHAKE_HZ * np.cos(
            2 * np.pi * SHAKE_HZ * (t + 0.5)))
    accel = np.column_stack([np.zeros(len(t)),
                             np.full(len(t), 9.81), np.zeros(len(t))])
    return Telemetry(time_s=t, gyro=gyro, accel=accel, model="synthetic")


# ------------------------------------------------------------------ units
def test_yaw_pitch_roundtrip_and_unwrap():
    from steadycut.framing.subject_coords import dir_to_yaw_pitch, yaw_pitch_to_dir
    for yaw, pitch in [(0, 0), (15, 5), (-170, -30), (179, 60), (90, -89)]:
        y2, p2 = dir_to_yaw_pitch(yaw_pitch_to_dir(yaw, pitch))
        assert abs(y2 - yaw) < 1e-9 and abs(p2 - pitch) < 1e-9
    assert unwrap_deg_series([170.0, -170.0]).tolist() == pytest.approx([170.0, 190.0])


def test_rectilinear_ray_names_its_centre_frame():
    """Centre pixel -> centre direction; a pixel right of centre -> yaw up."""
    from steadycut.framing.subject_coords import (
        body_dir_to_rectilinear_pixel, dir_to_yaw_pitch, rectilinear_pixel_ray)
    ray = rectilinear_pixel_ray(320.0, 240.0, 640, 480, 60.0, 10.0, -5.0)
    yaw, pitch = dir_to_yaw_pitch(ray)
    assert abs(yaw - 10.0) < 1e-9 and abs(pitch + 5.0) < 1e-9
    ray = rectilinear_pixel_ray(420.0, 240.0, 640, 480, 60.0, 10.0, 0.0)
    yaw, _ = dir_to_yaw_pitch(ray)
    expected = 10.0 + np.degrees(np.arctan(100.0 / (320.0 / np.tan(np.radians(30.0)))))
    assert abs(yaw - expected) < 1e-6
    # inverse round-trips the same point
    d = rectilinear_pixel_ray(200.0, 300.0, 640, 480, 60.0, -20.0, 15.0)
    px, py, front = body_dir_to_rectilinear_pixel(d, 640, 480, 60.0, -20.0, 15.0)
    assert front and abs(px - 200.0) < 1e-6 and abs(py - 300.0) < 1e-6


def test_attitudes_recover_known_rate_at_sync_offset():
    from steadycut.framing.subject_coords import (
        body_attitudes, sample_attitude, dir_to_yaw_pitch)
    from steadycut.testing.synthetic_profile import AXIS
    imu = _telemetry()
    t_s, q_w = body_attitudes(imu.time_s, imu.gyro, AXIS,
                              sync_offset_ms=OFFSET_MS)
    d_w = np.array([0.0, 0.0, 1.0])
    for t in (0.5, 1.5, 2.5):
        # world-fixed forward seen from body: yaw = -theta(t)
        from steadycut.framing.subject_coords import world_to_body_dir
        d_b = world_to_body_dir(d_w, sample_attitude(t_s, q_w, t))
        yaw, pitch = dir_to_yaw_pitch(d_b)
        # tolerance covers integrate's one-sample convention offset:
        # at 1 kHz under shake that is <0.1 deg here
        assert abs(yaw + float(_theta(t))) < 0.15
        assert abs(pitch) < 0.15


def test_world_body_and_view_roundtrips():
    from steadycut.framing.subject_coords import (
        body_dir_to_cam_dir, cam_ray_to_body_dir, world_to_body_dir,
        body_dir_to_world_dir, yaw_pitch_to_dir)
    rng = np.random.default_rng(0)
    q = rng.normal(size=4); q[0] = abs(q[0]) + 0.5; q /= np.linalg.norm(q)
    d = yaw_pitch_to_dir(-40.0, 20.0)
    back = world_to_body_dir(body_dir_to_world_dir(d, q), q)
    assert np.allclose(back, d, atol=1e-12)
    cam = body_dir_to_cam_dir(d, 30.0, -10.0, 5.0)
    assert np.allclose(cam_ray_to_body_dir(cam, 30.0, -10.0, 5.0), d, atol=1e-12)


def test_rotate_batch_q_single_dir():
    """Batch quaternions with one direction broadcast (and vice versa)."""
    from steadycut.framing.subject_coords import (
        body_dir_to_world_dir, world_to_body_dir, yaw_pitch_to_dir)
    rng = np.random.default_rng(1)
    qs = rng.normal(size=(5, 4)); qs[:, 0] = np.abs(qs[:, 0]) + 0.5
    qs /= np.linalg.norm(qs, axis=1, keepdims=True)
    d = yaw_pitch_to_dir(-40.0, 20.0)
    batch = world_to_body_dir(d, qs)
    assert batch.shape == (5, 3)
    for i, q in enumerate(qs):
        assert np.allclose(batch[i], world_to_body_dir(d, q), atol=1e-12)
    dirs = yaw_pitch_to_dir(np.array([-10.0, 0.0, 30.0]),
                            np.array([0.0, 10.0, -5.0]))
    one = body_dir_to_world_dir(dirs, qs[0])
    assert one.shape == (3, 3)
    for i in range(3):
        assert np.allclose(one[i], body_dir_to_world_dir(dirs[i], qs[0]),
                           atol=1e-12)


def _pts():
    # Base slots deliberately meaningless inside coverage (yaw 999,
    # pitch +35: a travel-holder-style tens-of-degrees pitch): the aim
    # must replace them wholesale.
    return [ControlPoint(t=float(t), yaw=999.0, pitch=35.0, roll=3.0)
            for t in range(5)]


def _aimed(pts, anchors, imu, axis_map, offset_ms, start=0.0):
    """World anchors -> slots through build_aim/compose.

    The production composition the CLI uses: framing pitch 0
    because the points handed in already carry the base pitch the
    test wants outside coverage (inside coverage the aim replaces
    all three slots either way). Returns (out, n, coverage,
    covered) with coverage/covered on the pts clock.
    """
    from steadycut.framing.aim import build_aim, compose
    from steadycut.steadycut import _world_aim_context
    anchors = sorted((float(t), float(y), float(p)) for t, y, p in anchors)
    pts = list(pts)
    if not anchors:
        return pts, 0, None, []
    ctx = _world_aim_context(imu, axis_map, offset_ms, anchors, start)
    aim = build_aim(
        pts, 0.0,
        world_anchors=tuple((t + start, y, p) for t, y, p in anchors),
        coverage=(anchors[0][0], anchors[-1][0]),
        world_context=ctx, world_start=start)
    out = compose(aim, pts)
    covered = [i for i, p in enumerate(pts)
               if anchors[0][0] <= p.t <= anchors[-1][0]]
    return out, len(anchors), (anchors[0][0], anchors[-1][0]), covered


def _aimed_track(pts, track_path, imu, axis_map, offset_ms, start=0.0):
    """JSON aim track -> _aimed (anchors are [[t, yaw, pitch], ...])."""
    anchors = sorted((float(t), float(y), float(p))
                     for t, y, p in json.load(open(track_path)))
    return _aimed(pts, anchors, imu, axis_map, offset_ms, start=start)


def _identity_attitudes(n=1001):
    t = np.arange(n) / 100.0
    q = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1))
    return t, q


def test_absolute_aim_override_fallback_and_seam():
    from steadycut.framing.subject_coords import apply_absolute_aim
    pts = _pts()
    t_s, q_w = _identity_attitudes()
    anchors = [(1.0, 170.0, 10.0), (3.0, -170.0, 20.0)]  # seam: short way
    out, covered = apply_absolute_aim(pts, anchors, t_s, q_w)
    assert covered == [1, 2, 3]
    assert out[0] is pts[0] and out[4] is pts[4]         # fallback, untouched
    assert out[1].yaw == pytest.approx(170.0)            # identity: aim exact
    assert out[1].pitch == pytest.approx(10.0)
    assert out[2].yaw == pytest.approx(180.0)            # halfway 170->190
    assert out[3].yaw == pytest.approx(190.0)            # -170 unwrapped
    assert out[3].pitch == pytest.approx(20.0)
    # Full rotation composed: covered roll comes from the raw attitude
    # (identity here, aim roll 0 in WORLD) -- never the base slot (3.0).
    # Uncovered points and every FOV slot pass through untouched.
    assert out[1].roll == pytest.approx(0.0)
    assert out[2].roll == pytest.approx(0.0)
    assert out[3].roll == pytest.approx(0.0)
    assert out[0].roll == 3.0 and out[4].roll == 3.0
    assert all(o.fov == p.fov for o, p in zip(out, pts))


def _matrix_angle_deg(m_a, m_b):
    """Axis angle (deg) between two rotation matrices, via the trace."""
    rel = m_a @ m_b.T
    return float(np.degrees(np.arccos(
        np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))))


def test_slot_quat_matches_view_matrix():
    """_slot_quat is view_matrix in quaternion spelling, poles included."""
    from steadycut.framing.subject_coords import (
        _quat_to_mat, _slot_quat, view_matrix)
    for yaw, pitch, roll in [(0.0, 0.0, 0.0), (114.0, -20.0, 10.0),
                             (170.0, 89.0, 3.0), (-179.0, 45.0, -170.0),
                             (10.0, -89.0, 179.0)]:
        q = _slot_quat(yaw, pitch, roll)
        assert np.allclose(_quat_to_mat(q), view_matrix(yaw, pitch, roll),
                           atol=1e-12), (yaw, pitch, roll)


def test_coverage_taper_formula_and_weight():
    """T = clamp(delta/240, 0.3, 1.0); w ends its ramp AT each edge."""
    from steadycut.framing.subject_coords import (
        coverage_taper_weight, edge_taper_s)
    assert edge_taper_s(114.0) == pytest.approx(114.0 / 240.0)
    assert edge_taper_s(10.0) == 0.3          # floor
    assert edge_taper_s(0.0) == 0.3           # floor even at zero angle
    assert edge_taper_s(300.0) == 1.0         # cap
    cov, taper = (2.0, 4.0), (0.5, 0.25)
    assert coverage_taper_weight(3.0, cov, taper) == 1.0
    assert coverage_taper_weight(1.0, cov, taper) == 0.0
    assert coverage_taper_weight(1.5, cov, taper) == 0.0   # ramp opens at 0
    assert coverage_taper_weight(1.75, cov, taper) == pytest.approx(0.5)
    assert coverage_taper_weight(2.0, cov, taper) == 1.0   # ends AT c0
    assert coverage_taper_weight(4.0, cov, taper) == 1.0   # exact until c1
    assert coverage_taper_weight(4.125, cov, taper) == pytest.approx(0.5)
    assert coverage_taper_weight(4.25, cov, taper) == 0.0
    assert coverage_taper_weight(5.0, cov, taper) == 0.0
    # No taper supplied: the hard step, and no coverage covers all.
    assert coverage_taper_weight(1.99, cov, None) == 0.0
    assert coverage_taper_weight(2.0, cov, None) == 1.0
    assert coverage_taper_weight(0.0, None, taper) == 1.0


def _frame_pts(n=360, fps=59.94):
    ts = [float(t) for t in np.arange(n) / fps] + [2.0, 4.0]
    return [ControlPoint(t=t, yaw=0.0, pitch=0.0, roll=0.0, fov=100.0)
            for t in sorted(ts)]


def test_coverage_taper_bounds_114deg_edge_step():
    """114 deg first anchor: no one-frame step, aim exact from c0.

    Identity attitude and a static zero base, so the base->aim axis
    angle at each edge is the anchor yaw itself (114 deg, T = 0.475).
    Per-frame rotation steps over the whole series (knots at frame
    cadence) must stay <= 7 deg -- the untapered composition steps
    the full 114 deg at c0 -- the recovered blend weight is monotone
    in each window, covered rotations equal the aim exactly, and
    points outside the windows are the original objects.
    """
    from steadycut.framing.subject_coords import (
        apply_absolute_aim, view_matrix)
    pts = _frame_pts()
    t_s, q_w = _identity_attitudes()
    anchors = [(2.0, 114.0, 0.0), (4.0, 114.0, 0.0)]
    out, covered = apply_absolute_aim(pts, anchors, t_s, q_w)
    taper = out.coverage_taper
    assert taper["tapered"] is True
    assert taper["entry_s"] == pytest.approx(114.0 / 240.0)
    assert taper["exit_s"] == pytest.approx(114.0 / 240.0)
    assert taper["entry_delta_deg"] == pytest.approx(114.0)
    mats = [view_matrix(p.yaw, p.pitch, p.roll) for p in out]
    steps = [_matrix_angle_deg(a, b) for a, b in zip(mats, mats[1:])]
    assert max(steps) <= 7.0, f"max per-frame step {max(steps):.3f} deg"
    aim_m = view_matrix(114.0, 0.0, 0.0)
    covered_set = set(covered)
    for i in covered:
        assert np.allclose(mats[i], aim_m, atol=1e-12), i
    at_c0 = next(i for i, p in enumerate(out) if p.t == 2.0)
    assert at_c0 in covered_set
    assert np.allclose(mats[at_c0], aim_m, atol=1e-12)
    # Recovered weight (angle from the identity base, over 114 deg)
    # is monotone up the entry ramp and monotone down the exit ramp.
    ident = np.eye(3)
    w_in = [_matrix_angle_deg(ident, mats[i]) / 114.0
            for i, p in enumerate(out) if 2.0 - taper["entry_s"] <= p.t < 2.0]
    w_out = [_matrix_angle_deg(ident, mats[i]) / 114.0
             for i, p in enumerate(out) if 4.0 < p.t <= 4.0 + taper["exit_s"]]
    assert w_in and all(b >= a - 1e-12 for a, b in zip(w_in, w_in[1:]))
    assert w_out and all(b <= a + 1e-12 for a, b in zip(w_out, w_out[1:]))
    # Outside the windows the original objects pass through untouched.
    for i, p in enumerate(out):
        if p.t < 2.0 - taper["entry_s"] or p.t > 4.0 + taper["exit_s"]:
            assert p is pts[i], i


def test_coverage_taper_blends_toward_gravity_levelled_aim():
    """The taper target is the gravity-levelled aim, not the raw one.

    World up tilted 25 deg toward world forward; identity attitude,
    aim yaw 90: the covered gravity roll is atan2(-sin25, cos25) =
    -25 deg (the covered branch's analytic value). If the taper
    blended toward the unleveled aim, the boundary into coverage
    would step by that roll; the whole series must stay <= 7 deg
    per frame instead.
    """
    from steadycut.framing.subject_coords import (
        apply_absolute_aim, view_matrix)
    pts = _frame_pts()
    t_s, q_w = _identity_attitudes()
    up = np.array([0.0, np.cos(np.radians(25.0)),
                   np.sin(np.radians(25.0))])
    out, covered = apply_absolute_aim(
        pts, [(2.0, 90.0, 0.0), (4.0, 90.0, 0.0)], t_s, q_w,
        gravity_up_world=up,
        gravity_body_transform=np.array([1.0, 1.0, 1.0]))
    assert out.coverage_taper["tapered"] is True
    assert out[covered[0]].roll == pytest.approx(-25.0)
    mats = [view_matrix(p.yaw, p.pitch, p.roll) for p in out]
    steps = [_matrix_angle_deg(a, b) for a, b in zip(mats, mats[1:])]
    assert max(steps) <= 7.0, f"max per-frame step {max(steps):.3f} deg"


def test_absolute_aim_cancels_real_gyro_shake():
    """Sparse anchors + 3 Hz/3 deg gyro shake: per-point conversion.

    Anchors sit at shake peaks (offset 1/12 s at 3 Hz). Per-point
    full-rotation composition samples the raw attitude at each point,
    so anchor-instant shake cannot leak into the result: the aim must
    land within 0.5 deg of the analytic body yaw everywhere inside
    coverage, base slots ignored.
    """
    from steadycut.framing.subject_coords import (
        apply_absolute_aim, body_attitudes)
    from steadycut.testing.synthetic_profile import AXIS
    hz = 1000.0
    t = np.arange(int(6 * hz)) / hz
    gyro = np.zeros((len(t), 3))
    gyro[:, 1] = AXIS.yaw[1] * (
        PAN_DPS + SHAKE_DEG * 2 * np.pi * SHAKE_HZ * np.cos(
            2 * np.pi * SHAKE_HZ * t))
    t_s, q_w = body_attitudes(t, gyro, AXIS)
    pts = [ControlPoint(t=float(tt), yaw=999.0, pitch=-12.0 + 35.0,
                        roll=0.0)
           for tt in t[::100]]
    anchors = [(float(a), 0.0, 0.0)
               for a in np.arange(2.0, 5.0, 1.0) + 1.0 / 12]
    out, _covered = apply_absolute_aim(pts, anchors, t_s, q_w)
    theta = PAN_DPS * t + SHAKE_DEG * np.sin(2 * np.pi * SHAKE_HZ * t)
    tt = np.array([p.t for p in out])
    errs = []
    for p, th in zip(out, np.interp(tt, t, theta)):
        if anchors[0][0] < p.t < anchors[-1][0]:
            e = (p.yaw + th + 180.0) % 360.0 - 180.0
            errs.append(abs(e))
    assert errs and max(errs) < 0.5, f"max shake-class aim err {max(errs):.3f}"


def test_absolute_aim_horizon_level_off_axis():
    """Roll-visible gate: horizon tilt under pitch+roll shake, off-axis.

    Body pitch AND roll shake (3 deg / 3 Hz each) in the gyro, fixed
    world aim (0/45/90 deg yaw). The delivered world->view rotation
    `view_matrix(slots) @ R_BODY_TO_WORLD^T` must equal the target
    `V(aim, roll 0 in WORLD)`: world up projects to view up, so the
    horizon tilt (atan2 of its view x/y) is constant -- gated at
    <0.5 deg peak-to-peak at every aim yaw -- and the aim direction
    projects to view forward (<0.5 deg).

    The base roll slot is compensating, not garbage: it is the roll
    the full composition produces at aim yaw 0 for each point (what
    an on-axis base path carries). Keeping that slot while replacing
    yaw/pitch is therefore correct at aim 0 by construction and can
    only fail off-axis, where it compensates body roll about body
    forward while the view axis has rotated away -- body pitch shake
    then rotates about the view axis and the horizon tilts. Base
    yaw/pitch remain garbage (999/+35) and must be replaced.
    """
    from steadycut.framing.subject_coords import (
        _quat_to_mat, apply_absolute_aim, body_attitudes, sample_attitude,
        view_matrix, yaw_pitch_to_dir)
    from steadycut.testing.synthetic_profile import AXIS
    hz = 1000.0
    t = np.arange(int(6 * hz)) / hz
    w = 2 * np.pi * SHAKE_HZ
    gyro = np.zeros((len(t), 3))
    gyro[:, AXIS.pitch[0]] = AXIS.pitch[1] * SHAKE_DEG * w * np.cos(w * t)
    gyro[:, AXIS.roll[0]] = AXIS.roll[1] * SHAKE_DEG * w * np.cos(w * t + 1.0)
    gyro[:, AXIS.yaw[0]] = AXIS.yaw[1] * PAN_DPS
    t_s, q_w = body_attitudes(t, gyro, AXIS)
    probe = [ControlPoint(t=float(tt), yaw=999.0, pitch=35.0, roll=0.0)
             for tt in t[::100]]
    # Compensating base roll, built directly (not via the function
    # under test): the roll slot of V(aim 0) @ R_BODY_TO_WORLD(t).
    from steadycut.stabilization.orientation import to_euler_zxy
    base_roll = [float(to_euler_zxy(
        sample_attitude(t_s, q_w, p.t)[None])[0][2]) for p in probe]
    pts = [dataclasses.replace(p, roll=r) for p, r in zip(probe, base_roll)]
    for aim_yaw in (0.0, 45.0, 90.0):
        anchors = [(0.0, aim_yaw, 0.0), (6.0, aim_yaw, 0.0)]
        out, _covered = apply_absolute_aim(pts, anchors, t_s, q_w)
        tilts, cerr = [], []
        for p in out:
            if not (0.2 < p.t < 5.8):
                continue
            vw = view_matrix(p.yaw, p.pitch, p.roll) @ _quat_to_mat(
                sample_attitude(t_s, q_w, p.t)).T
            up = vw @ np.array([0.0, 1.0, 0.0])
            tilts.append(np.degrees(np.arctan2(up[0], up[1])))
            fwd = vw @ yaw_pitch_to_dir(aim_yaw, 0.0)
            cerr.append(np.degrees(np.arccos(np.clip(fwd[2], -1, 1))))
        tilts = np.asarray(tilts)
        print(f"\naim yaw {aim_yaw}: horizon tilt p2p {np.ptp(tilts):.3f} deg "
              f"centre max {max(cerr):.3f} deg")
        assert tilts.size and np.ptp(tilts) < 0.5, (
            f"aim yaw {aim_yaw}: horizon tilt p2p {np.ptp(tilts):.3f} deg")
        assert max(cerr) < 0.5
        # Roll slot is composed per aim yaw, not the compensating
        # on-axis base roll carried through: off-axis it must differ.
        if aim_yaw == 90.0:
            rolls = [p.roll for p in out if 0.2 < p.t < 5.8]
            base = [r for r, p in zip(base_roll, pts) if 0.2 < p.t < 5.8]
            assert max(abs(a - b) for a, b in zip(rolls, base)) > 0.1


def test_absolute_aim_gravity_levelled_in_coverage():
    """Gravity gate: per-point gravity tilt, tilted WORLD, static shift.

    WORLD is tilted by a constant mount roll theta=5 deg about world
    forward at the first sample, so gravity up in WORLD is
    (sin theta, cos theta, 0) -- the probe convention in which a POV
    point carrying roll +theta is gravity-level. The static shift
    (+theta) runs FIRST, exactly as the path builder now applies it
    (`apply_shift` over every point), and the aim is then composed
    with that gravity vector (`gravity_up_world`).

    Inside coverage the horizon tilt against GRAVITY must be <0.5 deg
    at aim yaw 0/45/90 and aim pitch 0 and 30: the composed roll
    carries each point's own gravity tilt, and the constant static
    shift must not reach there (it acts about the view axis and
    would re-tilt the horizon at every aim yaw) -- it does not,
    because the covered roll is replaced without ever reading the
    base roll. WORLD-level composition with no gravity correction
    must FAIL this gate: its gravity tilt is the
    full mount roll on-axis (5.00 deg at aim 0/pitch 0, 5.77 at
    pitch 30). Outside coverage the shift applies unchanged.
    """
    from steadycut.framing.subject_coords import (
        _quat_to_mat, apply_absolute_aim, body_attitudes, sample_attitude,
        view_matrix)
    from steadycut.stabilization.level import apply_shift
    from steadycut.testing.synthetic_profile import AXIS
    th = 5.0
    a = np.radians(th)
    up_gravity_w = np.array([np.sin(a), np.cos(a), 0.0])
    t = np.arange(4000) / 1000.0
    t_s, q_w = body_attitudes(t, np.zeros((len(t), 3)), AXIS)
    pts = [ControlPoint(t=float(x), yaw=0.0, pitch=0.0, roll=0.0)
           for x in t[::500]]
    outside = ControlPoint(t=5.0, yaw=0.0, pitch=0.0, roll=0.0)

    def gravity_tilts(out):
        tilts = []
        for p in out[:-1]:
            vw = view_matrix(p.yaw, p.pitch, p.roll) @ _quat_to_mat(
                sample_attitude(t_s, q_w, p.t)).T
            u = vw @ up_gravity_w
            tilts.append(np.degrees(np.arctan2(u[0], u[1])))
        return tilts

    for aim_yaw in (0.0, 45.0, 90.0):
        for aim_pitch in (0.0, 30.0):
            anchors = [(0.0, aim_yaw, aim_pitch), (4.0, aim_yaw, aim_pitch)]
            shifted = apply_shift(pts + [outside], th)
            out, _covered = apply_absolute_aim(
                shifted, anchors, t_s, q_w,
                gravity_up_world=up_gravity_w)
            tilt_g = gravity_tilts(out)
            print(f"\naim {aim_yaw}/{aim_pitch}: horizon tilt vs gravity "
                  f"{np.mean(tilt_g):+.3f} deg")
            assert max(abs(v) for v in tilt_g) < 0.5
            # Outside coverage the aim left the point alone and the
            # shift applied there unchanged.
            assert out[-1].roll == pytest.approx(th)
            # Falsifier: WORLD-level composition (no gravity
            # correction) leaves the mount roll on-axis and must
            # exceed the gate wherever the tilt exists.
            old_out, _old_covered = apply_absolute_aim(
                shifted, anchors, t_s, q_w)
            old_tilt = gravity_tilts(old_out)
            if aim_yaw < 90.0:
                assert max(abs(v) for v in old_tilt) > 0.5, (
                    f"aim {aim_yaw}/{aim_pitch}: old skip behaviour "
                    f"unexpectedly passes the gravity gate")


def test_absolute_aim_replaces_roll_without_reading_the_base_roll():
    """Covered slots are independent of the base roll (ordering pin).

    The static shift now runs in the path builder, before the aim
    override, instead of after it with covered indices skipped. That
    reorder is sound only because apply_absolute_aim replaces covered
    yaw/pitch/roll from the composed aim and raw attitude without
    reading p.roll: two base paths differing only in roll (0 vs 999)
    must produce identical covered slots and keep their difference
    outside coverage. If a covered slot ever reads the base roll,
    levelling-before-aim stops matching levelling-skipping-coverage.
    """
    from steadycut.framing.subject_coords import (
        apply_absolute_aim, body_attitudes)
    from steadycut.testing.synthetic_profile import AXIS
    t = np.arange(6000) / 1000.0
    t_s, q_w = body_attitudes(t, np.zeros((len(t), 3)), AXIS)

    def make_pts(roll):
        pts = [ControlPoint(t=float(x), yaw=3.0, pitch=-2.0, roll=roll)
               for x in t[::1000]]
        return pts + [ControlPoint(t=5.0, yaw=3.0, pitch=-2.0, roll=roll)]

    anchors = [(0.0, 10.0, 5.0), (4.0, 20.0, -5.0)]
    aimed_a, covered_a = apply_absolute_aim(make_pts(0.0), anchors, t_s, q_w)
    aimed_b, covered_b = apply_absolute_aim(make_pts(999.0), anchors,
                                            t_s, q_w)
    assert covered_a == covered_b
    assert covered_a  # the pin is vacuous without covered points
    for i in covered_a:
        assert aimed_a[i].yaw == aimed_b[i].yaw
        assert aimed_a[i].pitch == aimed_b[i].pitch
        assert aimed_a[i].roll == aimed_b[i].roll
    assert aimed_a[-1].roll == 0.0
    assert aimed_b[-1].roll == 999.0


def test_aim_track_world_to_body_rotates_with_attitude():
    from steadycut.framing.subject_coords import (
        aim_track_world_to_body, body_attitudes)
    from steadycut.testing.synthetic_profile import AXIS
    imu = _telemetry()
    t_s, q_w = body_attitudes(imu.time_s, imu.gyro, AXIS,
                              sync_offset_ms=OFFSET_MS)
    body = aim_track_world_to_body([(0.5, W_YAW, W_PITCH), (2.0, W_YAW, W_PITCH)],
                                   t_s, q_w)
    # tolerance: orientation.integrate applies the first delta at sample 0,
    # a one-sample (1 ms at 1 kHz, <0.1 deg even under shake) offset.
    assert body[0][1] == pytest.approx(W_YAW - float(_theta(0.5)), abs=0.15)
    assert body[1][1] == pytest.approx(W_YAW - float(_theta(2.0)), abs=0.15)
    assert all(abs(b[2] - W_PITCH) < 1e-9 for b in body)


def test_aimed_track_clip_relative_times(tmp_path):
    """Anchor times are clip-relative (the pts clock); IMU stamps are
    absolute. With start=100 the same anchors must land on the same
    body slots as with start=0 on time-shifted telemetry."""
    import dataclasses as _dc
    from steadycut.testing.synthetic_profile import AXIS
    imu = _telemetry()
    track = tmp_path / "aim.json"
    track.write_text(json.dumps([[0.5, W_YAW, W_PITCH], [2.0, W_YAW, W_PITCH]]))
    pts = [_dc.replace(_pts()[2], t=0.5), _dc.replace(_pts()[2], t=2.0)]
    out0, _, cov0, covd0 = _aimed_track(pts, track, imu, AXIS, OFFSET_MS)
    shifted = Telemetry(time_s=imu.time_s + 100.0, gyro=imu.gyro,
                        accel=imu.accel, model="synthetic")
    out1, _, cov1, covd1 = _aimed_track(pts, track, shifted, AXIS, OFFSET_MS,
                                       start=100.0)
    assert cov0 == cov1 == (0.5, 2.0)
    assert covd0 == covd1 == [0, 1]
    for a, b in zip(out0, out1):
        assert abs(a.yaw - b.yaw) < 1e-9 and abs(a.pitch - b.pitch) < 1e-9


def test_aimed_track_empty_track_passes_through(tmp_path):
    """Empty anchor list: no IndexError, points unchanged, no coverage."""
    from steadycut.testing.synthetic_profile import AXIS
    track = tmp_path / "aim.json"
    track.write_text("[]")
    pts = _pts()
    out, n, cov, covered = _aimed_track(
        pts, track, _telemetry(), AXIS, OFFSET_MS)
    assert n == 0 and cov is None and covered == []
    assert [(p.yaw, p.pitch, p.roll) for p in out] == \
        [(p.yaw, p.pitch, p.roll) for p in pts]


def _axis_signs(axis_map):
    return np.array([axis_map.pitch[1], axis_map.yaw[1],
                     axis_map.roll[1]], float)


def _expected_body_transform(axis_map):
    """P * S componentwise, stated independently of the production
    helper: P = (-1, 1, 1) is `tilt_from_gravity`'s pattern (the
    sphere-frame up the validated base levelling reads), S the
    axis-map signs (the tracker-frame accel)."""
    return tuple(float(p * sg) for p, sg in
                 zip((-1, 1, 1), _axis_signs(axis_map)))


def _raw_accel_from_tracker_body(body, axis_map):
    """Raw accel columns as a real file stores them: the tracker
    body triple (right, up, forward) x scale, signed per axis map
    into the pitch/yaw/roll raw columns. `body` is (..., 3)."""
    cols = [axis_map.pitch[0], axis_map.yaw[0], axis_map.roll[0]]
    signs = _axis_signs(axis_map)
    acc = np.zeros_like(np.asarray(body, float))
    for i, (c, sg) in enumerate(zip(cols, signs)):
        acc[..., c] = sg * np.asarray(body, float)[..., i]
    return acc


def _rendered_tilt(view, q, up_tracker_world, axis_map):
    """Gravity tilt of world up in the composed view, through the
    per-point BODY transform (the composition the render slot
    applies): u = V @ X @ R_WORLD_TO_BODY @ up_tracker."""
    from steadycut.framing.subject_coords import world_to_body_dir
    ub = world_to_body_dir(up_tracker_world, q) * np.array(
        _expected_body_transform(axis_map))
    u = view @ ub
    return float(np.degrees(np.arctan2(u[0], u[1])))


def test_aimed_track_gravity_from_measure_shift_theta(tmp_path):
    """CLI sourcing: the roll component of gravity-up in tracker
    WORLD, recovered from a fixture synthesised as a real file
    stores accel (raw = axis signs x tracker body triple).

    Static body, tracker up (sin 5, cos 5, 0): the sphere-frame up
    is X @ up = (sin 5, -cos 5, 0), so `tilt_from_gravity` on the
    raw columns reads roll 175 / pitch 0 -- the base levelling's
    settled reading of this attitude. Through the aim composition the
    covered horizon must be gravity-level (through the per-point
    transform) at aim pitch 30 too. Falsifiers, asserted in-code:
    the raw unsigned triple as the tracker up and the
    levelconv-pattern vector as the tracker up
    (double transform at reading) must both FAIL at some aim.
    """
    from steadycut.framing.subject_coords import (
        _quat_to_mat, apply_absolute_aim, body_attitudes, sample_attitude,
        view_matrix)
    from steadycut.stabilization.level import tilt_from_gravity
    from steadycut.testing.synthetic_profile import AXIS
    th = 5.0
    a = np.radians(th)
    up_tracker_w = np.array([np.sin(a), np.cos(a), 0.0])
    t = np.arange(4000) / 1000.0
    raw = _raw_accel_from_tracker_body(up_tracker_w * 9.81, AXIS)
    pitch_tilt, roll_tilt = tilt_from_gravity(raw, AXIS)
    assert pitch_tilt == pytest.approx(0.0)
    assert roll_tilt == pytest.approx(180.0 - th)
    imu = Telemetry(time_s=t, gyro=np.zeros((len(t), 3)),
                    accel=np.tile(raw, (len(t), 1)), model="synthetic")
    t_s, q_w = body_attitudes(t, imu.gyro, AXIS)
    xform = _expected_body_transform(AXIS)
    track = tmp_path / "aim.json"
    pts = [ControlPoint(t=float(x), yaw=0.0, pitch=0.0, roll=0.0)
           for x in t[::500]]

    def max_tilt(out):
        worst = 0.0
        for pt in out:
            vw = view_matrix(pt.yaw, pt.pitch, pt.roll) @ _quat_to_mat(
                sample_attitude(t_s, q_w, pt.t)).T
            u = vw @ (np.array(xform) * up_tracker_w)
            worst = max(worst, abs(float(
                np.degrees(np.arctan2(u[0], u[1])))))
        return worst

    for aim_yaw in (0.0, 45.0, 90.0):
        track.write_text(json.dumps(
            [[0.0, aim_yaw, 30.0], [4.0, aim_yaw, 30.0]]))
        out, _n, _cov, _covered = _aimed_track(
            pts, track, imu, AXIS, 0.0)
        for pt in out:
            tilt = _rendered_tilt(
                view_matrix(pt.yaw, pt.pitch, pt.roll),
                sample_attitude(t_s, q_w, pt.t), up_tracker_w, AXIS)
            assert abs(tilt) < 0.5, f"aim yaw {aim_yaw}: gravity tilt {tilt:+.3f}"
        # Falsifiers: wrong tracker-frame up vectors, correct reading.
        cols = [AXIS.pitch[0], AXIS.yaw[0], AXIS.roll[0]]
        raw_triple = raw[cols] / 9.81
        mutants = {
            "xm": raw_triple,
            "parent-as-tracker": np.array([-raw_triple[0], raw_triple[1],
                                           raw_triple[2]]),
        }
        for label, up_mut in mutants.items():
            old, _c = apply_absolute_aim(
                pts, [(0.0, aim_yaw, 30.0), (4.0, aim_yaw, 30.0)],
                t_s, q_w, gravity_up_world=up_mut,
                gravity_body_transform=xform)
            assert max_tilt(old) > 0.5, (
                f"aim yaw {aim_yaw}: {label} sourcing unexpectedly "
                f"passes (tilt {max_tilt(old):.3f})")


def test_aimed_track_gravity_pitched_origin(tmp_path):
    """CLI sourcing, pitched origin: gravity-up needs pitch AND roll.

    Static body (zero gyro) with tracker up (0, cos 15, sin 15):
    raw columns as a real file stores them (signs x tracker body),
    so `tilt_from_gravity` reads pitch -15 / roll 180 (the sphere
    up is (0, -cos 15, -sin 15)). Through the aim composition
    the covered horizon must be gravity-level through the
    per-point transform at aim yaw 45/90 and aim pitch 0/30.

    This fixture validates the z (roll-axis) sign of the transform:
    the ground-truth tracker up is stated independently of the
    sourcing code, and a sign flip on z in the reading transform
    mirrors the sphere up across the y axis and fails the same
    gate. Falsifiers asserted in-code: theta-only sourcing (roll tilt only, identity
    reading) and the raw-unsigned
    sourcing (raw triple as tracker up) must FAIL the 0.5 deg
    gate somewhere over the four aims.

    Limits, stated plainly: constant accel + static body, so the
    window median is this one vector at every sample. Real head
    motion inside the window is exercised by the rotating-head
    gate below and the env-gated real-file gate.
    """
    from steadycut.framing.subject_coords import (
        _quat_to_mat, apply_absolute_aim, body_attitudes, sample_attitude,
        view_matrix)
    from steadycut.stabilization.level import tilt_from_gravity
    from steadycut.testing.synthetic_profile import AXIS
    ph = 15.0
    a = np.radians(ph)
    up_tracker_w = np.array([0.0, np.cos(a), np.sin(a)])
    t = np.arange(4000) / 1000.0
    raw = _raw_accel_from_tracker_body(up_tracker_w * 9.81, AXIS)
    pitch_tilt, roll_tilt = tilt_from_gravity(raw, AXIS)
    assert pitch_tilt == pytest.approx(-ph)
    assert roll_tilt == pytest.approx(180.0)
    imu = Telemetry(time_s=t, gyro=np.zeros((len(t), 3)),
                    accel=np.tile(raw, (len(t), 1)), model="synthetic")
    t_s, q_w = body_attitudes(t, imu.gyro, AXIS)
    xform = _expected_body_transform(AXIS)
    track = tmp_path / "aim.json"
    pts = [ControlPoint(t=float(x), yaw=0.0, pitch=0.0, roll=0.0)
           for x in t[::500]]

    def max_tilt(out):
        worst = 0.0
        for pt in out:
            vw = view_matrix(pt.yaw, pt.pitch, pt.roll) @ _quat_to_mat(
                sample_attitude(t_s, q_w, pt.t)).T
            u = vw @ (np.array(xform) * up_tracker_w)
            worst = max(worst, abs(float(
                np.degrees(np.arctan2(u[0], u[1])))))
        return worst

    falsifier_worst = {"theta-only": 0.0, "xm": 0.0}
    cols = [AXIS.pitch[0], AXIS.yaw[0], AXIS.roll[0]]
    for aim_yaw in (45.0, 90.0):
        for aim_pitch in (0.0, 30.0):
            anchors = [(0.0, aim_yaw, aim_pitch), (4.0, aim_yaw, aim_pitch)]
            track.write_text(json.dumps(
                [[0.0, aim_yaw, aim_pitch], [4.0, aim_yaw, aim_pitch]]))
            out, _n, _cov, _covered = _aimed_track(
                pts, track, imu, AXIS, 0.0)
            tilt_new = max_tilt(out)
            assert tilt_new < 0.5, (
                f"aim {aim_yaw}/{aim_pitch}: gravity tilt {tilt_new:+.3f}")
            old, _c = apply_absolute_aim(
                pts, anchors, t_s, q_w,
                gravity_up_world=np.array([0.0, 1.0, 0.0]))
            falsifier_worst["theta-only"] = max(
                falsifier_worst["theta-only"], max_tilt(old))
            old2, _c = apply_absolute_aim(
                pts, anchors, t_s, q_w,
                gravity_up_world=raw[cols] / 9.81,
                gravity_body_transform=xform)
            falsifier_worst["xm"] = max(
                falsifier_worst["xm"], max_tilt(old2))
    for label, worst in falsifier_worst.items():
        assert worst > 0.5, (
            f"{label} sourcing unexpectedly passes the pitched-origin "
            f"gate (worst tilt {worst:.3f} deg)")


def test_aimed_track_gravity_rotating_head(tmp_path):
    """Head rotating inside the window: WORLD-expressed signed median.

    Body pitches at a constant rate throughout (80 deg over the
    4 s window) while accel is synthesised per sample from one
    fixed tracker-WORLD up, stored in raw columns as a real file
    stores them (axis signs x tracker body triple). The raw accel
    median over the window is a mid-swing body attitude read as
    WORLD (the pre-WORLD sourcing): it differs from the true up
    by tens of degrees, and renders levelled to it sit rolled by
    that much. Per-sample WORLD expression recovers the true up
    exactly (zero gyro integration error: constant rate), so
    covered points keep the true up on camera up within tolerance
    at several aim yaws/pitches (pitched and yawed aims included).
    At the pre-fix sourcing this fails by >20 deg.

    Limits, stated plainly: pitch-only motion cannot distinguish
    the levelconv-pattern sourcing from the signed sourcing plus
    per-point transform used here (pitch rotation commutes with
    the flip about the pitch axis), which is why the yaw/roll/
    pitch gate below exists; on real footage the levelconv-pattern
    world vectors spread by tens of degrees under general head
    motion (see `_coverage_gravity_up_world`).
    """
    from types import SimpleNamespace

    from steadycut.framing.subject_coords import (
        body_attitudes, sample_attitude, view_matrix,
        world_to_body_dir)
    from steadycut.testing.synthetic_profile import AXIS

    def _dir(pitch_deg, roll_deg):
        p, r = np.radians(pitch_deg), np.radians(roll_deg)
        return np.array([np.cos(p) * np.sin(r), np.cos(p) * np.cos(r),
                         np.sin(p)])
    t = np.arange(0.0, 4.0, 0.005)
    gyro = np.zeros((len(t), 3))
    # AXIS pitch = (2, -1): body pitch rate = -raw col2, so raw
    # col2 = -20 deg/s gives body pitch rate +20 deg/s about x
    # (body_attitudes/integrate take degrees/second).
    gyro[:, AXIS.pitch[0]] = -20.0
    t_stamps, q_w = body_attitudes(t, gyro, AXIS)
    up_true = _dir(15.0, 20.0)
    body = (world_to_body_dir(np.tile(up_true, (len(t), 1)), q_w)
            * 9.81)
    acc = _raw_accel_from_tracker_body(body, AXIS)
    imu = SimpleNamespace(time_s=t, gyro=gyro, accel=acc,
                          battery=None)
    pts = [ControlPoint(tt, 0.0, 0.0, 0.0) for tt in
           (0.5, 1.5, 2.5, 3.5)]
    for yaw, pitch in ((0.0, 0.0), (45.0, 0.0), (45.0, 30.0),
                       (-90.0, 10.0), (120.0, -20.0)):
        tp = tmp_path / "anchors.json"
        tp.write_text(json.dumps(
            [[0.0, yaw, pitch], [4.0, yaw, pitch]]))
        out, _n, _cov, _covered = _aimed_track(
            list(pts), str(tp), imu, AXIS, 0.0)
        for pt in out:
            tilt = _rendered_tilt(
                view_matrix(pt.yaw, pt.pitch, pt.roll),
                sample_attitude(t_stamps, q_w, pt.t), up_true, AXIS)
            assert abs(tilt) < 1.0, (yaw, pitch, pt.t, tilt)


def _fallback_expected(pts, anchors, imu, axis_map, start=0.0):
    """Direct `apply_absolute_aim` with the signed fallback up.

    Mirrors the fallback sourcing in `_world_aim_context` (first-30-s
    accel median, axis-map signed, normalised, read through the
    per-point BODY transform) so a test can assert the integration
    took the fallback branch, not coverage.
    """
    from steadycut.framing.subject_coords import (apply_absolute_aim,
                                                  body_attitudes)
    t_stamps, q_w = body_attitudes(imu.time_s, imu.gyro, axis_map)
    times = np.asarray(imu.time_s, float)
    m = (times >= times[0]) & (times < times[0] + 30.0)
    g_median = np.median(np.asarray(imu.accel, float)[m], axis=0)
    cols = [axis_map.pitch[0], axis_map.yaw[0], axis_map.roll[0]]
    up = np.array([float(g_median[c]) for c in cols]) * _axis_signs(axis_map)
    up /= float(np.linalg.norm(up))
    out, covered = apply_absolute_aim(
        pts, [(t + start, y, p) for t, y, p in anchors],
        t_stamps, q_w, time_offset=start, gravity_up_world=up,
        gravity_body_transform=_expected_body_transform(axis_map))
    return out, covered, up


def test_coverage_gravity_fallback_empty_window():
    """Coverage window outside the IMU span: None, then fallback.

    Anchors at t=100..104 s against a 4 s IMU: the coverage window
    holds no sample on the attitude-stamp clock, so
    `_coverage_gravity_up_world` returns None and the integration
    levels with the signed first-30-s fallback -- asserted by
    exact equality with the direct fallback computation.
    """
    from types import SimpleNamespace

    from steadycut.framing.subject_coords import body_attitudes
    from steadycut.steadycut import _coverage_gravity_up_world
    from steadycut.testing.synthetic_profile import AXIS

    t = np.arange(0.0, 4.0, 0.005)
    gyro = np.zeros((len(t), 3))
    body = np.array([0.2, 0.95, 0.1])
    body = body / np.linalg.norm(body) * 9.81
    acc = _raw_accel_from_tracker_body(
        np.tile(body, (len(t), 1)), AXIS)
    imu = SimpleNamespace(time_s=t, gyro=gyro, accel=acc, battery=None)
    t_stamps, q_w = body_attitudes(t, gyro, AXIS)
    anchors = [(100.0, 30.0, 0.0), (104.0, 30.0, 0.0)]
    assert _coverage_gravity_up_world(
        imu, AXIS, t_stamps, q_w, anchors, 0.0) is None
    pts = [ControlPoint(tt, 0.0, 0.0, 0.0)
           for tt in (100.5, 102.0, 103.5)]
    out, n, cov, covered = _aimed(
        list(pts), anchors, imu, AXIS, 0.0)
    exp, exp_cov, _up = _fallback_expected(list(pts), anchors, imu, AXIS)
    assert cov == (100.0, 104.0) and covered == exp_cov
    for got, want in zip(out, exp):
        assert (got.yaw, got.pitch, got.roll) == \
               (want.yaw, want.pitch, want.roll)


def test_coverage_gravity_fallback_cancelling_vectors():
    """Rotating head, constant body accel: vectors cancel -> None.

    Yaw rate 90 deg/s for a full turn with the accel constant in
    tracker BODY (the construction the None branch exists for):
    the WORLD-expressed vectors make a full circle in the plane
    perpendicular to the yaw axis (body vector x-dominant, so the
    circle does not pass near a pole), their median norm
    collapses below 0.5, `_coverage_gravity_up_world` returns None
    and the integration falls back to the signed raw median (exact
    equality with the direct fallback computation).
    """
    from types import SimpleNamespace

    from steadycut.framing.subject_coords import body_attitudes
    from steadycut.steadycut import _coverage_gravity_up_world
    from steadycut.testing.synthetic_profile import AXIS

    t = np.arange(0.0, 4.0, 0.005)
    gyro = np.zeros((len(t), 3))
    # AXIS yaw = (1, -1): body yaw rate -90 deg/s via raw col1 = +90.
    gyro[:, AXIS.yaw[0]] = -90.0 * AXIS.yaw[1]
    body = np.array([0.95, 0.2, 0.1])
    body = body / np.linalg.norm(body) * 9.81
    acc = _raw_accel_from_tracker_body(
        np.tile(body, (len(t), 1)), AXIS)
    imu = SimpleNamespace(time_s=t, gyro=gyro, accel=acc, battery=None)
    t_stamps, q_w = body_attitudes(t, gyro, AXIS)
    anchors = [(0.0, 30.0, 0.0), (4.0, 30.0, 0.0)]
    assert _coverage_gravity_up_world(
        imu, AXIS, t_stamps, q_w, anchors, 0.0) is None
    pts = [ControlPoint(tt, 0.0, 0.0, 0.0) for tt in (0.5, 2.0, 3.5)]
    out, n, cov, covered = _aimed(
        list(pts), anchors, imu, AXIS, 0.0)
    exp, exp_cov, _up = _fallback_expected(list(pts), anchors, imu, AXIS)
    assert covered == exp_cov
    for got, want in zip(out, exp):
        assert (got.yaw, got.pitch, got.roll) == \
               (want.yaw, want.pitch, want.roll)


def test_coverage_gravity_up_yaw_roll_pitch_frame(tmp_path):
    """Yaw+roll+pitch head motion: the recovered up is frame-pinned.

    Constant body rates about all three axes (pitch 15, yaw -25,
    roll 10 deg/s) with accel synthesised per sample from one fixed
    tracker-WORLD up, stored in raw columns as a real file stores
    them. Recovery must be exact (<1 deg tilt at covered points,
    recovered up <1 deg from the true tracker up). Pitch-only
    motion (the gate above) is blind to the frame choice: pitch
    rotation commutes with the flip about the pitch axis between
    the levelconv-pattern sourcing and the signed sourcing plus
    per-point transform. Under yaw+roll both rejected sourcings
    fail this gate by tens of degrees -- asserted in-code as
    falsifiers: the levelconv-pattern WORLD median with identity
    reading and the raw unsigned WORLD
    median with identity reading.
    """
    from types import SimpleNamespace

    from steadycut.framing.subject_coords import (
        apply_absolute_aim, body_attitudes, body_dir_to_world_dir,
        sample_attitude, view_matrix, world_to_body_dir)
    from steadycut.steadycut import _coverage_gravity_up_world
    from steadycut.testing.synthetic_profile import AXIS

    def _dir(pitch_deg, roll_deg):
        p, r = np.radians(pitch_deg), np.radians(roll_deg)
        return np.array([np.cos(p) * np.sin(r), np.cos(p) * np.cos(r),
                         np.sin(p)])
    t = np.arange(0.0, 4.0, 0.005)
    gyro = np.zeros((len(t), 3))
    # Body rates (pitch about x, yaw about y, roll about z) in deg/s;
    # raw col = rate * axis sign (AXIS signs are all -1).
    for comp, rate in ((AXIS.pitch, 15.0), (AXIS.yaw, -25.0),
                       (AXIS.roll, 10.0)):
        gyro[:, comp[0]] = rate * comp[1]
    t_stamps, q_w = body_attitudes(t, gyro, AXIS)
    up_true = _dir(15.0, 20.0)
    body = (world_to_body_dir(np.tile(up_true, (len(t), 1)), q_w)
            * 9.81)
    acc = _raw_accel_from_tracker_body(body, AXIS)
    imu = SimpleNamespace(time_s=t, gyro=gyro, accel=acc,
                          battery=None)
    rec = _coverage_gravity_up_world(
        imu, AXIS, t_stamps, q_w, [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0)], 0.0)
    assert rec is not None
    ang = float(np.degrees(np.arccos(np.clip(rec @ up_true, -1, 1))))
    assert ang < 1.0, ang
    pts = [ControlPoint(tt, 0.0, 0.0, 0.0) for tt in
           (0.5, 1.5, 2.5, 3.5)]
    cols = [AXIS.pitch[0], AXIS.yaw[0], AXIS.roll[0]]

    def _median_up(pattern):
        v = acc[:, cols] * np.array(pattern, float)
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        w = body_dir_to_world_dir(v, q_w)
        med = np.median(w, axis=0)
        return med / np.linalg.norm(med)

    mutants = {
        "levelconv-pattern": _median_up((-1, 1, 1)),
        "raw-unsigned": _median_up((1, 1, 1)),
    }
    mutant_worst = {label: 0.0 for label in mutants}
    for yaw, pitch in ((0.0, 0.0), (45.0, 0.0), (45.0, 30.0),
                       (-90.0, 10.0), (120.0, -20.0)):
        tp = tmp_path / "anchors.json"
        tp.write_text(json.dumps(
            [[0.0, yaw, pitch], [4.0, yaw, pitch]]))
        out, _n, _cov, _covered = _aimed_track(
            list(pts), str(tp), imu, AXIS, 0.0)
        for label, up_mut in mutants.items():
            old, _c = apply_absolute_aim(
                list(pts), [(0.0, yaw, pitch), (4.0, yaw, pitch)],
                t_stamps, q_w, gravity_up_world=up_mut)
            for pt in old:
                tilt = _rendered_tilt(
                    view_matrix(pt.yaw, pt.pitch, pt.roll),
                    sample_attitude(t_stamps, q_w, pt.t), up_true, AXIS)
                mutant_worst[label] = max(mutant_worst[label], abs(tilt))
        for pt in out:
            tilt = _rendered_tilt(
                view_matrix(pt.yaw, pt.pitch, pt.roll),
                sample_attitude(t_stamps, q_w, pt.t), up_true, AXIS)
            assert abs(tilt) < 1.0, (yaw, pitch, pt.t, tilt)
    for label, worst in mutant_worst.items():
        assert worst > 5.0, (
            f"{label} sourcing unexpectedly passes the yaw/roll/pitch "
            f"gate (worst tilt {worst:.2f} deg)")


def test_aimed_track_gravity_combined_pitch_roll(tmp_path):
    """CLI sourcing, combined pitch+roll: the up must come from the
    accel vector, not from scalar tilts.

    Static body (zero gyro), so tracker WORLD is the body frame at
    the first sample and at every sample. Ground truth is the
    tracker up `(ux, uy, uz)` below, stated independently of the
    sourcing code; raw columns hold it as a real file stores them
    (axis signs x tracker body). Inverting `tilt_from_gravity`'s
    own definitions on those raw columns gives pitch tilt -p and
    roll tilt 180-r for tracker up `(cos p sin r, cos p cos r,
    sin p)`. Reconstructing an up from those scalar tilts, `view_matrix(0, -pitch_tilt,
    roll_tilt).T @ (0, 1, 0)` with
    an identity reading, is exact only when pitch or roll is
    zero, so it must FAIL this gate when both are nonzero (asserted
    in-code over the aim grid); the direct signed-vector sourcing
    read through the per-point transform must be at 0 deg (gate
    0.5).

    Limits, as in the pitched-origin gate: constant accel +
    static body, so the window median is one vector throughout
    and head motion inside the window is not exercised.
    """
    from steadycut.framing.subject_coords import (
        _quat_to_mat, apply_absolute_aim, body_attitudes, sample_attitude,
        view_matrix)
    from steadycut.stabilization.level import tilt_from_gravity
    from steadycut.testing.synthetic_profile import AXIS
    t = np.arange(4000) / 1000.0
    cases = [(20.0, 15.0), (30.0, 30.0), (66.0, 10.0)]
    track = tmp_path / "aim.json"
    pts = [ControlPoint(t=float(x), yaw=0.0, pitch=0.0, roll=0.0)
           for x in t[::500]]
    xform = np.array(_expected_body_transform(AXIS))
    old_worst_all = 0.0
    for roll_deg, pitch_deg in cases:
        r, p = np.radians(roll_deg), np.radians(pitch_deg)
        up_tracker_w = np.array([np.cos(p) * np.sin(r),
                                 np.cos(p) * np.cos(r), np.sin(p)])
        raw = _raw_accel_from_tracker_body(up_tracker_w * 9.81, AXIS)
        pitch_tilt, roll_tilt = tilt_from_gravity(raw, AXIS)
        assert pitch_tilt == pytest.approx(-pitch_deg)
        assert roll_tilt == pytest.approx(180.0 - roll_deg)
        imu = Telemetry(time_s=t, gyro=np.zeros((len(t), 3)),
                        accel=np.tile(raw, (len(t), 1)), model="synthetic")
        t_s, q_w = body_attitudes(t, imu.gyro, AXIS)

        def max_tilt(out):
            worst = 0.0
            for q in out:
                vw = view_matrix(q.yaw, q.pitch, q.roll) @ _quat_to_mat(
                    sample_attitude(t_s, q_w, q.t)).T
                u = vw @ (xform * up_tracker_w)
                worst = max(worst, abs(float(
                    np.degrees(np.arctan2(u[0], u[1])))))
            return worst

        up_old = view_matrix(0.0, -pitch_tilt, roll_tilt).T @ \
            np.array([0.0, 1.0, 0.0])
        for aim_yaw in (0.0, 30.0, 45.0, 90.0):
            for aim_pitch in (0.0, 30.0):
                anchors = [(0.0, aim_yaw, aim_pitch),
                           (4.0, aim_yaw, aim_pitch)]
                track.write_text(json.dumps(
                    [[0.0, aim_yaw, aim_pitch], [4.0, aim_yaw, aim_pitch]]))
                out, _n, _cov, _covered = _aimed_track(
                    pts, track, imu, AXIS, 0.0)
                tilt_new = max_tilt(out)
                assert tilt_new < 0.5, (
                    f"roll {roll_deg:.0f}/pitch {pitch_deg:.0f} aim "
                    f"{aim_yaw:.0f}/{aim_pitch:.0f}: gravity tilt "
                    f"{tilt_new:+.3f}")
                old, _c = apply_absolute_aim(
                    pts, anchors, t_s, q_w, gravity_up_world=up_old)
                old_worst_all = max(old_worst_all, max_tilt(old))
    assert old_worst_all > 0.5, (
        f"old-Euler reconstruction unexpectedly passes the combined "
        f"gate (worst tilt {old_worst_all:.2f} deg)")


def test_real_x4_render_path_roll_gate():
    """Env-gated (`STEADYCUT_TEST_REAL_X4_DIR`): delivered roll vs
    per-sample gravity on X4 ski footage, through the real
    render-path slots (`build_gyro_path` base + the production aim
    composition at a fixed centred aim).

    Reference up is independent of the candidate only in its
    sourcing (locally median-filtered per-sample vs the
    candidate's single coverage median): both share the signed
    accel and the literal X4 transform (1, -1, -1), which rests on
    the base-path audit, not on this gate. Reference: accel
    signed by the axis map, expressed in WORLD per sample, locally
    median-filtered (2 s), read at each point through the literal
    X4 transform (1, -1, -1) -- the transform the base-path audit
    pins (base slots sit at median tilt -1.6/+0.1 deg against the
    levelconv-pattern up, per-sample locally median-filtered over
    2 s, on file002/file006, one-off
    audit measurement). The
    candidate uses a single global coverage median plus the
    production transform, so the residual measures accel spread
    (linear accel, settle) plus any frame error. Falsifiers:
    levelconv-pattern WORLD sourcing with identity reading and
    raw unsigned sourcing must FAIL. The file002 margin is wide (levelconv p95
    166.9 vs the 12.0 threshold); on file006 it is thin
    (levelconv p95 14.6 vs 12.0, p50 5.9).
    Windows: file002 stationary
    40-52 s (sync +10 ms), file006 moving 475-489 s (sync +60 ms).

    Environment-sensitive: this gate passes under the repo venv
    interpreter (candidate p95 3.3/5.0 deg) but failed under a
    `uv run` interpreter/OpenCV build (file002 candidate p95
    29.1 deg), so a failure here may be build sensitivity, not a
    sourcing regression.
    """
    import os
    from pathlib import Path as _P

    root = os.environ.get("STEADYCUT_TEST_REAL_X4_DIR")
    if not root:
        pytest.skip("set STEADYCUT_TEST_REAL_X4_DIR to the X4 ski tree")
    from scipy.ndimage import median_filter

    from steadycut.core.pipeline import (
        ClipSpec, build_gyro_path, compose_slots)
    from steadycut.framing.subject_coords import (
        apply_absolute_aim, body_attitudes, body_dir_to_world_dir,
        sample_attitude, view_matrix, _quat_to_mat)
    from steadycut.ingest.cameras import registry
    from steadycut.ingest.telemetry import read_telemetry
    from steadycut.render.stitch import StitchSpec

    cases = [
        ("VID_20260115_120619_00_002-Original", 40.0, 12.0, 10.0),
        ("VID_20260115_131835_00_006-Original", 475.0, 14.0, 60.0),
    ]
    for dirname, seg, dur, off in cases:
        insvs = sorted((_P(root) / dirname).glob("*.insv"))
        if not insvs:
            pytest.skip(f"missing {dirname} under STEADYCUT_TEST_REAL_X4_DIR")
        insv = str(insvs[0])
        ident = registry.identify(insv)
        prof = ident["profile"]
        am = prof.axis_map
        assert (am.pitch[1], am.yaw[1], am.roll[1]) == (-1, -1, -1), (
            "literal (1,-1,-1) transform below assumes the X4 axis map")
        imu = read_telemetry(insv, profile=prof)
        cols = [am.pitch[0], am.yaw[0], am.roll[0]]
        signs = _axis_signs(am)
        xform = np.array([1.0, -1.0, -1.0])
        t_s, q_w_all = body_attitudes(imu.time_s, imu.gyro, am,
                                      sync_offset_ms=off)
        spec = ClipSpec(source=insv, start=seg, duration=dur,
                        framing_pitch=-12.0,
                        fov=float(prof.max_useful_hfov["4:3"]),
                        size=(480, 360), profile=prof,
                        stitch=StitchSpec(method="blend"))
        base = compose_slots(build_gyro_path(spec, stamp_offset_ms=off),
                             spec.framing_pitch)
        anchors = [(0.0, 0.0, -12.0), (dur, 0.0, -12.0)]
        cand, _n, _cov, covered = _aimed(
            list(base), anchors, imu, am, off, start=seg)
        # Local reference: signed world accel, 2 s median filter.
        sel = np.flatnonzero((t_s >= seg - 2) & (t_s <= seg + dur + 2))
        v = np.asarray(imu.accel, float)[sel][:, cols] * signs
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        w = body_dir_to_world_dir(v, q_w_all[sel])
        dt = float(np.median(np.diff(t_s[sel])))
        k = max(1, int(round(2.0 / dt)) | 1)
        wf = np.column_stack([median_filter(w[:, i], size=k,
                                            mode="nearest")
                              for i in range(3)])
        wf = wf / np.maximum(np.linalg.norm(wf, axis=1, keepdims=True),
                             1e-300)

        def tilts(slots):
            tq = np.array([slots[i].t + seg for i in covered])
            r_w2b = np.transpose(_quat_to_mat(sample_attitude(
                t_s, q_w_all, tq)), (0, 2, 1))
            uw = np.column_stack([np.interp(tq, t_s[sel], wf[:, i])
                                  for i in range(3)])
            refb = np.einsum("nij,nj->ni", r_w2b, uw) * xform
            yaw = np.array([slots[i].yaw for i in covered])
            pit = np.array([slots[i].pitch for i in covered])
            rol = np.array([slots[i].roll for i in covered])
            uv = np.einsum("nij,nj->ni", view_matrix(yaw, pit, rol), refb)
            return np.degrees(np.arctan2(uv[:, 0], uv[:, 1]))

        def median_up(pattern):
            vv = np.asarray(imu.accel, float)[sel][:, cols] * \
                np.array(pattern, float)
            vv = vv / np.linalg.norm(vv, axis=1, keepdims=True)
            ww = body_dir_to_world_dir(vv, q_w_all[sel])
            med = np.median(ww, axis=0)
            return med / np.linalg.norm(med)

        t_cand = tilts(cand)
        p95_cand = float(np.percentile(np.abs(t_cand), 95))
        print(f"\n{dirname}: candidate p95abs {p95_cand:.1f} deg")
        assert p95_cand < 12.0, (
            f"{dirname}: delivered p95abs tilt {p95_cand:.1f} deg")
        for label, pattern in (("levelconv-pattern", (-1, 1, 1)),
                               ("raw-unsigned", (1, 1, 1))):
            mut, _c = apply_absolute_aim(
                list(base), [(a[0] + seg, a[1], a[2]) for a in anchors],
                t_s, q_w_all, time_offset=seg,
                gravity_up_world=median_up(pattern))
            t_mut = tilts(mut)
            p50_mut = float(np.percentile(np.abs(t_mut), 50))
            p95_mut = float(np.percentile(np.abs(t_mut), 95))
            print(f"{dirname}: {label} p50abs {p50_mut:.1f} "
                  f"p95abs {p95_mut:.1f} deg")
            assert p95_mut > 12.0 and p95_mut > p95_cand, (
                f"{dirname}: {label} falsifier does not fail "
                f"(p95abs {p95_mut:.1f} vs candidate {p95_cand:.1f})")


def test_predicted_up_series_requires_body_transform():
    """The sphere-frame reading transform has no default.

    Both an explicit None and an omitted argument refuse, and
    the identity diagonal is the explicit way to ask for the
    untransformed (already sphere-frame) reading.
    """
    from steadycut.framing.subject_coords import predicted_up_series
    t_stamps = np.array([0.0, 10.0])
    q_w = np.array([[1., 0, 0, 0], [1., 0, 0, 0]])
    with pytest.raises(ValueError, match="gravity_body_transform"):
        predicted_up_series([0.0], t_stamps, q_w, [0., 1., 0.], None)
    with pytest.raises(TypeError):
        predicted_up_series([0.0], t_stamps, q_w, [0., 1., 0.])
    out = predicted_up_series([0.0], t_stamps, q_w, [0., 2., 0.],
                              (1.0, 1.0, 1.0))
    assert np.allclose(out, [[0., 1., 0.]], atol=1e-9)


def test_predicted_up_series_sphere_frame_oracle_under_motion():
    """GT joint motion: the T path lands on the sphere-frame up.

    Ground truth is an independent attitude (scipy rotations:
    pan, excursion pitch and lean together); the tracker up is
    stated in BODY-at-first-sample coords, so the sphere-frame
    oracle is T @ R_rel(t)^T @ up with R_rel from the GT matrices
    directly -- no subject_coords sampling or integration on the
    oracle side. The production transform helper must equal the
    P*S diagonal stated by `_expected_body_transform`, the
    explicit-T series must match the oracle, and the identity
    reading must miss it by >100 deg median, so the pin cannot
    pass with the transform dropped.
    """
    from scipy.spatial.transform import Rotation as Rot
    from steadycut.framing.subject_coords import (
        body_attitudes, predicted_up_series)
    from steadycut.stabilization import orientation as _O
    from steadycut.testing import synthetic_motion as _mot
    from steadycut.testing.synthetic_profile import AXIS
    hz, dur = 200.0, 6.0
    t = np.arange(int(dur * hz)) / hz

    def _axis(axis, deg):
        v = np.zeros((len(t), 3))
        v[:, axis] = np.radians(deg)
        return _O.from_rotvec(v)

    q_gt = _O._mul(_O._mul(
        _axis(1, 25.0 * np.sin(2 * np.pi * 0.15 * t)),
        _axis(0, -45.0 + 20.0 * np.sin(2 * np.pi * 0.30 * t))),
        _axis(2, 30.0 * np.sin(2 * np.pi * 0.40 * t)))
    rates = _mot.body_rates(q_gt, 1.0 / hz)   # (pitch, yaw, roll) body
    raw = np.zeros_like(rates)
    for comp, (col, sign) in enumerate(
            [(AXIS.pitch[0], AXIS.pitch[1]), (AXIS.yaw[0], AXIS.yaw[1]),
             (AXIS.roll[0], AXIS.roll[1])]):
        raw[:, col] = sign * rates[:, comp]
    t_s, q_w = body_attitudes(t, raw, AXIS)
    up_tracker = np.array([0.15, 1.0, 0.1])
    up_tracker /= np.linalg.norm(up_tracker)
    xform = _expected_body_transform(AXIS)
    from steadycut.steadycut import _gravity_body_transform
    assert _gravity_body_transform(AXIS) == xform
    qt = np.arange(0.5, dur - 0.5, 0.1)
    out = predicted_up_series(qt, t_s, q_w, up_tracker, xform)
    r_gt = Rot.from_quat(q_gt[:, [1, 2, 3, 0]]).as_matrix()
    idx = np.searchsorted(t, qt)
    raw_oracle = np.einsum(
        "nji,j->ni", np.einsum("ij,njk->nik", r_gt[0].T, r_gt[idx]),
        up_tracker)
    oracle = raw_oracle * np.array(xform)
    oracle /= np.linalg.norm(oracle, axis=1, keepdims=True)

    def _angle(a, b):
        return np.degrees(np.arccos(np.clip(
            np.einsum("ij,ij->i", a, b), -1, 1)))

    err = _angle(out, oracle)
    assert err.max() < 0.05, f"sphere-frame up off oracle by {err.max():.3f} deg"
    ident = predicted_up_series(qt, t_s, q_w, up_tracker, (1.0, 1.0, 1.0))
    miss = _angle(ident, oracle)
    assert np.median(miss) > 100.0, (
        f"identity reading unexpectedly tracks the sphere oracle "
        f"(median miss {np.median(miss):.1f} deg)")


def test_cli_flag_and_envelope_key_together():
    from steadycut.job import ENVELOPE_KEYS
    from steadycut.steadycut import build_parser
    ns = build_parser().parse_args(["x.insv"])
    assert ns.absolute_aim_track is None
    assert "absolute_aim_track" in ENVELOPE_KEYS


def test_nanotrack_model_entry_pinned():
    from steadycut import models
    m = models.MODELS["nanotrack"]
    assert len(m.files) == 2
    for f in m.files:
        assert len(f.sha256) == 64 and f.size > 0
        assert f.rev == "248663fde6bf7c40190cf10ee396d5662919ecd3"
        assert f.repo == "github:HonglinChu/SiamTrackers"
        # github: repo form resolves to a pinned raw URL, never the Hub
        assert models._url(f) == (
            f"https://raw.githubusercontent.com/HonglinChu/SiamTrackers/"
            f"{f.rev}/{f.path}")
    # hermetic: verify against the local cache only when it is present
    root = models.models_dir() / "nanotrack"
    for f in m.files:
        p = root / f.path.rsplit("/", 1)[-1]
        if p.exists():
            assert models._verified(p, f), p


# ------------------------------------------------------------------ stack
def _render_stack(tmp, aim):
    """Known world marker -> source frames (GT attitude) -> real reframe.

    With aim=True the absolute aim track (two anchors, the clip ends)
    overrides the base path; with aim=False the render is the plain
    build_gyro_path POV -- the falsifier the centre assertion judges.
    The gyro shake is real (in _telemetry), and the aim must still
    centre the marker whatever the base slots are.
    """
    from steadycut.core.pipeline import build_gyro_path
    from steadycut.ingest import telemetry as tele_mod
    from steadycut.render.reframe import render
    from steadycut.testing.synthetic_profile import AXIS, make_spec

    cols, rows = 2048, 1024
    frames = []
    for k in range(NFRAMES + 2):
        img = np.zeros((rows, cols), np.uint8)
        d = _gt_body_dir(k / FPS)
        lon = np.degrees(np.arctan2(d[0], d[2]))
        lat = np.degrees(np.arcsin(d[1]))
        x = int((lon + 180.0) / 360.0 * cols) % cols
        y = int((90.0 - lat) / 180.0 * rows)
        cv2.circle(img, (x, y), 9, 255, -1)
        frames.append(cv2.GaussianBlur(img, (3, 3), 0))
    src = tmp / "sphere.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
         "-s", f"{cols}x{rows}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p", str(src)],
        input=np.stack(frames).tobytes(), check=True)

    imu = _telemetry()
    orig = tele_mod.read_telemetry
    tele_mod.read_telemetry = lambda path, profile=None: imu
    try:
        spec = make_spec(src, DUR)
        base = build_gyro_path(spec, stamp_offset_ms=OFFSET_MS)
    finally:
        tele_mod.read_telemetry = orig

    pts = base
    if aim:
        track = tmp / "aim.json"
        track.write_text(json.dumps(
            [[0.0, W_YAW, W_PITCH], [DUR, W_YAW, W_PITCH]]))
        pts, n, _cov, _covered = _aimed_track(base, track, imu, AXIS, OFFSET_MS)
        assert n == 2
    out = tmp / "rendered.mp4"
    render(src, out, pts, size=(960, 720), input_projection="equirect",
           input_fov=360.0, dual_stream=False, start=0.0,
           duration=DUR, preset="ultrafast")
    return out, pts, imu


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    return _render_stack(tmp_path_factory.mktemp("t1b_aim"), aim=True)


@pytest.fixture(scope="module")
def stack_noaim(tmp_path_factory):
    return _render_stack(tmp_path_factory.mktemp("t1b_noaim"), aim=False)


def _judge(rendered_stack, offset_ms):
    """(centre_errs, recovery_errs) in deg over judged frames.

    centre_err: angle between the marker's rendered ray and the output
    forward [0,0,1] -- the aim-visible measure (0 iff the marker sits
    at the output centre pixel). It never inverts the render slots, so
    a no-op aim cannot pass it. recovery_err: the original known-answer
    measure (pixel -> body ray via the rendered slots -> world via the
    IMU attitude at `offset_ms`), kept because it is the half that can
    see sync-offset errors.
    """
    from steadycut.framing.subject_coords import (
        body_attitudes, body_dir_to_world_dir, cam_ray_to_body_dir,
        dir_to_yaw_pitch, sample_attitude,
        yaw_pitch_to_dir)
    from steadycut.testing import synthetic_check as chk
    from steadycut.testing import synthetic_scene as scn
    from steadycut.testing.synthetic_profile import AXIS
    rendered, pts, imu = rendered_stack
    t_s, q_w = body_attitudes(imu.time_s, imu.gyro, AXIS,
                              sync_offset_ms=offset_ms)
    pt = np.array([p.t for p in pts])
    pyaw = unwrap_deg_series([p.yaw for p in pts])
    ppit = np.array([p.pitch for p in pts])
    prol = np.array([p.roll for p in pts])
    d_w = yaw_pitch_to_dir(W_YAW, W_PITCH)
    centre, rec = [], []
    # Start at frame 10, not 0: output frame 0 renders with the SECOND
    # frame's command (measured: recovery at t=0 is 0.87 deg out, at
    # t=1/30 it is 0.16 deg -- a pre-existing sendcmd first-frame edge,
    # the same reason the e2e reframe test judges p95 over frames).
    for k in range(10, NFRAMES, 10):
        frame = scn.read_frame(rendered, k)
        found = chk.detect_markers(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
        if not len(found):
            continue
        px = found[np.argmin(np.linalg.norm(
            found - np.array([480.0, 360.0]), axis=1))]
        # Delivered-frame ray: the e2e-measured inverse of
        # synthetic_check.project (separate per-axis scales, v_fov =
        # hfov*H/W) -- NOT the pinhole crop ray: v360's vertical scale
        # differs from the horizontal by tan(v/2)/tan(h/2) here.
        ray_cam = np.array([
            (px[0] - 480.0) / (480.0 / np.tan(np.radians(60.0))),
            -(px[1] - 360.0) / (360.0 / np.tan(np.radians(45.0))),
            1.0])
        ray_cam = ray_cam / np.linalg.norm(ray_cam)
        centre.append(float(np.degrees(np.arccos(
            np.clip(ray_cam[2], -1.0, 1.0)))))
        t = k / FPS
        d_b = cam_ray_to_body_dir(
            ray_cam, float(np.interp(t, pt, pyaw)),
            float(np.interp(t, pt, ppit)), float(np.interp(t, pt, prol)))
        d_r = body_dir_to_world_dir(
            d_b, sample_attitude(t_s, q_w, t))
        rec.append(float(np.degrees(np.arccos(
            np.clip(np.dot(d_r, d_w), -1.0, 1.0)))))
    return np.asarray(centre), np.asarray(rec)


def test_known_answer_centred_and_recovered(stack):
    centre, errs = _judge(stack, OFFSET_MS)
    assert len(errs) >= 8, f"marker judged in only {len(errs)} frames"
    print(f"\ncentre errors deg: median {np.median(centre):.3f} "
          f"max {centre.max():.3f} n={len(centre)}")
    print(f"known-answer errors deg: median {np.median(errs):.3f} "
          f"max {errs.max():.3f} n={len(errs)}")
    # Stated tolerance: marker at the output centre (480, 360) within
    # 0.5 deg along its rendered ray, in EACH judged frame.
    assert centre.max() < 0.5
    assert errs.max() < 0.5


def test_noaim_render_misses_centre(stack_noaim):
    """Falsifier: the same render without the aim must fail the centre
    gate -- this is what the recovery-only assertion could not see."""
    centre, _ = _judge(stack_noaim, OFFSET_MS)
    assert len(centre) >= 3, f"marker judged in only {len(centre)} frames"
    print(f"\nno-aim centre errors deg: median {np.median(centre):.3f} "
          f"max {centre.max():.3f} n={len(centre)}")
    assert np.median(centre) > 0.5


def test_wrong_sync_offset_exceeds_gate(stack):
    """Control: dropping the sync offset on recovery must fail the gate,
    otherwise the stack test cannot see offset errors at all."""
    _, errs = _judge(stack, 0.0)
    assert len(errs) >= 8 and np.median(errs) > 0.5
