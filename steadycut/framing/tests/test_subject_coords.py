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
    point carrying roll +theta is gravity-level. The aim is composed
    with that gravity vector (`gravity_up_world`), then the static
    shift (+theta) runs through the CLI helper
    `apply_level_shift_outside_coverage` at the covered indices the
    aim itself returned.

    Inside coverage the horizon tilt against GRAVITY must be <0.5 deg
    at aim yaw 0/45/90 and aim pitch 0 and 30: the composed roll
    carries each point's own gravity tilt, and the constant static
    shift must not be added there (it acts about the view axis and
    would re-tilt the horizon at every aim yaw). WORLD-level
    composition (static shift skipped, no gravity correction)
    must FAIL this gate: its gravity tilt is the full
    mount roll on-axis (5.00 deg at aim 0/pitch 0, 5.77 at pitch 30).
    Outside coverage the shift applies unchanged.
    """
    from steadycut.framing.subject_coords import (
        _quat_to_mat, apply_absolute_aim, body_attitudes, sample_attitude,
        view_matrix)
    from steadycut.steadycut import apply_level_shift_outside_coverage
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
            aimed, covered = apply_absolute_aim(
                pts + [outside], anchors, t_s, q_w,
                gravity_up_world=up_gravity_w)
            out = apply_level_shift_outside_coverage(aimed, th, covered)
            tilt_g = gravity_tilts(out)
            print(f"\naim {aim_yaw}/{aim_pitch}: horizon tilt vs gravity "
                  f"{np.mean(tilt_g):+.3f} deg")
            assert max(abs(v) for v in tilt_g) < 0.5
            # Outside coverage the aim left the point alone and the
            # shift applies there unchanged.
            assert out[-1].roll == pytest.approx(th)
            # Falsifier: skip-only composition (no gravity
            # correction) leaves the mount roll on-axis and must
            # exceed the gate wherever the tilt exists.
            old, old_covered = apply_absolute_aim(
                pts + [outside], anchors, t_s, q_w)
            old_out = apply_level_shift_outside_coverage(
                old, th, old_covered)
            old_tilt = gravity_tilts(old_out)
            if aim_yaw < 90.0:
                assert max(abs(v) for v in old_tilt) > 0.5, (
                    f"aim {aim_yaw}/{aim_pitch}: old skip behaviour "
                    f"unexpectedly passes the gravity gate")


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


def test_apply_absolute_aim_track_clip_relative_times(tmp_path):
    """Anchor times are clip-relative (the pts clock); IMU stamps are
    absolute. With start=100 the same anchors must land on the same
    body slots as with start=0 on time-shifted telemetry."""
    import dataclasses as _dc
    from steadycut.steadycut import apply_absolute_aim_track
    from steadycut.testing.synthetic_profile import AXIS
    imu = _telemetry()
    track = tmp_path / "aim.json"
    track.write_text(json.dumps([[0.5, W_YAW, W_PITCH], [2.0, W_YAW, W_PITCH]]))
    pts = [_dc.replace(_pts()[2], t=0.5), _dc.replace(_pts()[2], t=2.0)]
    out0, _, cov0, covd0 = apply_absolute_aim_track(pts, track, imu, AXIS, OFFSET_MS)
    shifted = Telemetry(time_s=imu.time_s + 100.0, gyro=imu.gyro,
                        accel=imu.accel, model="synthetic")
    out1, _, cov1, covd1 = apply_absolute_aim_track(pts, track, shifted, AXIS, OFFSET_MS,
                                       start=100.0)
    assert cov0 == cov1 == (0.5, 2.0)
    assert covd0 == covd1 == [0, 1]
    for a, b in zip(out0, out1):
        assert abs(a.yaw - b.yaw) < 1e-9 and abs(a.pitch - b.pitch) < 1e-9


def test_apply_absolute_aim_track_empty_track_passes_through(tmp_path):
    """Empty anchor list: no IndexError, points unchanged, no coverage."""
    from steadycut.steadycut import apply_absolute_aim_track
    from steadycut.testing.synthetic_profile import AXIS
    track = tmp_path / "aim.json"
    track.write_text("[]")
    pts = _pts()
    out, n, cov, covered = apply_absolute_aim_track(
        pts, track, _telemetry(), AXIS, OFFSET_MS)
    assert n == 0 and cov is None and covered == []
    assert [(p.yaw, p.pitch, p.roll) for p in out] == \
        [(p.yaw, p.pitch, p.roll) for p in pts]


def test_apply_absolute_aim_track_gravity_from_measure_shift_theta(tmp_path):
    """CLI sourcing: the roll component of gravity-up in WORLD is
    `measure_shift`'s theta (zero pitch tilt in this fixture; the
    pitched-origin gate covers the pitch component).

    Accel is built so `measure_shift` reads +5 deg (body-frame accel
    x component -sin(5), the sign the settled shift formula expects);
    the world-frame gravity-up is then (sin 5, cos 5, 0). Through the
    track helper the covered horizon must be gravity-level at aim
    pitch 30 too -- using the raw accel vector as the world up would
    flip the x sign and double the tilt instead.
    """
    from steadycut.framing.subject_coords import (
        _quat_to_mat, body_attitudes, sample_attitude, view_matrix)
    from steadycut.stabilization.level import measure_shift
    from steadycut.steadycut import apply_absolute_aim_track
    from steadycut.testing.synthetic_profile import AXIS
    th = 5.0
    a = np.radians(th)
    up_gravity_w = np.array([np.sin(a), np.cos(a), 0.0])
    t = np.arange(4000) / 1000.0
    # raw accel whose reordered body triple is (-sin, cos, 0) * 9.81
    cols = [AXIS.pitch[0], AXIS.yaw[0], AXIS.roll[0]]
    body_accel = np.array([-np.sin(a), np.cos(a), 0.0]) * 9.81
    raw = np.zeros(3)
    for c, v in zip(cols, body_accel):
        raw[c] = v
    imu = Telemetry(time_s=t, gyro=np.zeros((len(t), 3)),
                    accel=np.tile(raw, (len(t), 1)), model="synthetic")
    assert measure_shift(imu, 0.0, 4.0, AXIS)["shift_deg"] == \
        pytest.approx(th)
    t_s, q_w = body_attitudes(t, imu.gyro, AXIS)
    track = tmp_path / "aim.json"
    pts = [ControlPoint(t=float(x), yaw=0.0, pitch=0.0, roll=0.0)
           for x in t[::500]]
    for aim_yaw in (0.0, 45.0, 90.0):
        track.write_text(json.dumps(
            [[0.0, aim_yaw, 30.0], [4.0, aim_yaw, 30.0]]))
        out, _n, _cov, _covered = apply_absolute_aim_track(
            pts, track, imu, AXIS, 0.0)
        for p in out:
            vw = view_matrix(p.yaw, p.pitch, p.roll) @ _quat_to_mat(
                sample_attitude(t_s, q_w, p.t)).T
            u = vw @ up_gravity_w
            tilt = np.degrees(np.arctan2(u[0], u[1]))
            assert abs(tilt) < 0.5, f"aim yaw {aim_yaw}: gravity tilt {tilt:+.3f}"


def test_apply_absolute_aim_track_gravity_pitched_origin(tmp_path):
    """CLI sourcing, pitched origin: gravity-up needs pitch AND roll.

    Static body (zero gyro) with a constant accel whose reordered
    body triple is (0, cos 15, sin 15) * 9.81, so `tilt_from_gravity`
    reads pitch tilt +15 / roll 0 (the pitch channel's validated
    convention) and gravity-up in WORLD -- the body frame at the
    first sample, hence at every sample here -- is
    (0, cos 15, sin 15). Through `apply_absolute_aim_track` the
    covered horizon must be gravity-level at aim yaw 45/90 and aim
    pitch 0/30.

    This fixture is what validates the pitch SIGN: the ground-truth
    up above is stated independently of the sourcing code, and the
    sourcing takes the forward (z) component unchanged -- a sign
    flip on z would mirror the up across the y axis and fail the
    same gate instead of levelling it. The falsifier is theta-only
    sourcing (roll tilt only,
    up = (sin theta, cos theta, 0) with theta=0 here): it must FAIL
    the same 0.5 deg gate by 10.73/13.80/15.00/17.19 deg at aim
    45/0, 45/30, 90/0, 90/30.

    Limits, stated plainly: constant accel + static body, so the
    first-30s median the sourcing uses is this one vector at every
    sample and the window-median-vs-origin-attitude caveat in
    `apply_absolute_aim_track` cannot bite here. Real head motion
    inside the window is not exercised by this gate.
    """
    from steadycut.framing.subject_coords import (
        _quat_to_mat, apply_absolute_aim, body_attitudes, sample_attitude,
        view_matrix)
    from steadycut.stabilization.level import (
        measure_shift, tilt_from_gravity)
    from steadycut.steadycut import apply_absolute_aim_track
    from steadycut.testing.synthetic_profile import AXIS
    ph = 15.0
    a = np.radians(ph)
    up_gravity_w = np.array([0.0, np.cos(a), np.sin(a)])
    t = np.arange(4000) / 1000.0
    # raw accel whose reordered body triple is (0, cos15, sin15) * 9.81
    cols = [AXIS.pitch[0], AXIS.yaw[0], AXIS.roll[0]]
    body_accel = up_gravity_w * 9.81
    raw = np.zeros(3)
    for c, v in zip(cols, body_accel):
        raw[c] = v
    imu = Telemetry(time_s=t, gyro=np.zeros((len(t), 3)),
                    accel=np.tile(raw, (len(t), 1)), model="synthetic")
    pitch_tilt, roll_tilt = tilt_from_gravity(raw, AXIS)
    assert pitch_tilt == pytest.approx(ph)
    assert roll_tilt == pytest.approx(0.0)
    theta = measure_shift(imu, 0.0, 4.0, AXIS)["shift_deg"]
    assert theta == pytest.approx(0.0)
    t_s, q_w = body_attitudes(t, imu.gyro, AXIS)
    track = tmp_path / "aim.json"
    pts = [ControlPoint(t=float(x), yaw=0.0, pitch=0.0, roll=0.0)
           for x in t[::500]]

    def max_tilt(out):
        worst = 0.0
        for p in out:
            vw = view_matrix(p.yaw, p.pitch, p.roll) @ _quat_to_mat(
                sample_attitude(t_s, q_w, p.t)).T
            u = vw @ up_gravity_w
            worst = max(worst, abs(float(
                np.degrees(np.arctan2(u[0], u[1])))))
        return worst

    for aim_yaw in (45.0, 90.0):
        for aim_pitch in (0.0, 30.0):
            anchors = [(0.0, aim_yaw, aim_pitch), (4.0, aim_yaw, aim_pitch)]
            track.write_text(json.dumps(
                [[0.0, aim_yaw, aim_pitch], [4.0, aim_yaw, aim_pitch]]))
            out, _n, _cov, _covered = apply_absolute_aim_track(
                pts, track, imu, AXIS, 0.0)
            tilt_new = max_tilt(out)
            print(f"\naim {aim_yaw}/{aim_pitch}: pitched-origin gravity "
                  f"tilt new {tilt_new:.3f} deg")
            assert tilt_new < 0.5, (
                f"aim {aim_yaw}/{aim_pitch}: gravity tilt {tilt_new:+.3f}")
            # Falsifier: theta-only sourcing must
            # fail the same gate wherever the pitch shows.
            ta = np.radians(theta)
            old, _c = apply_absolute_aim(
                pts, anchors, t_s, q_w,
                gravity_up_world=np.array([np.sin(ta), np.cos(ta), 0.0]))
            tilt_old = max_tilt(old)
            print(f"aim {aim_yaw}/{aim_pitch}: theta-only tilt "
                  f"{tilt_old:.2f} deg")
            assert tilt_old > 0.5, (
                f"aim {aim_yaw}/{aim_pitch}: theta-only sourcing "
                f"unexpectedly passes the pitched-origin gate")


def test_apply_absolute_aim_track_gravity_rotating_head(tmp_path):
    """Head rotating inside the window: WORLD-expressed accel median.

    Body pitches at a constant rate throughout (80 deg over the
    4 s window) while accel is synthesised per sample from one
    fixed WORLD up, inverted through the settled body convention
    (-gx, gy, gz). The raw accel median over the window is a
    mid-swing body attitude read as WORLD (the pre-fix sourcing):
    it differs from the true up by tens of degrees, and renders
    levelled to it sit rolled by that much. Per-sample WORLD
    expression recovers the true up exactly in that convention
    (zero gyro integration error: constant rate), so covered points
    keep the true up on camera up within tolerance at several aim
    yaws/pitches. At the pre-fix sourcing this fails by >20 deg.

    Limits, stated plainly: "exactly" is scoped to the levelconv
    frame (-gx, gy, gz) the accel was synthesised in -- the frame
    `measure_shift` levelling is validated in. Pitch-only motion
    cannot distinguish that frame from the axis-map signed frame
    (pitch rotation commutes with the pattern difference), which is
    why the yaw/roll/pitch gate below exists; on real footage the
    levelconv-pattern world vectors spread by tens of degrees
    under general head motion and their median is an approximation
    (see `_coverage_gravity_up_world`).
    """
    from types import SimpleNamespace

    from steadycut.framing.subject_coords import (
        body_attitudes, sample_attitude, view_matrix,
        world_to_body_dir)
    from steadycut.steadycut import apply_absolute_aim_track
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
    up_true = _dir(15.0, 20.0)  # (cos p sin r, cos p cos r, sin p)
    body = (world_to_body_dir(np.tile(up_true, (len(t), 1)), q_w)
            * 9.81)
    acc = np.zeros((len(t), 3))
    # invert levelconv body (-gx, gy, gz) = body * 9.81
    acc[:, AXIS.pitch[0]] = -body[:, 0]
    acc[:, AXIS.yaw[0]] = body[:, 1]
    acc[:, AXIS.roll[0]] = body[:, 2]
    imu = SimpleNamespace(time_s=t, gyro=gyro, accel=acc,
                          battery=None)
    pts = [ControlPoint(tt, 0.0, 0.0, 0.0) for tt in
           (0.5, 1.5, 2.5, 3.5)]
    for yaw, pitch in ((0.0, 0.0), (45.0, 0.0), (45.0, 30.0),
                       (-90.0, 10.0), (120.0, -20.0)):
        tp = tmp_path / "anchors.json"
        tp.write_text(json.dumps(
            [[0.0, yaw, pitch], [4.0, yaw, pitch]]))
        out, _n, _cov, _covered = apply_absolute_aim_track(
            list(pts), str(tp), imu, AXIS, 0.0)
        for pt in out:
            tc = pt.t
            q = sample_attitude(t_stamps, q_w, tc)
            uc = view_matrix(pt.yaw, pt.pitch, pt.roll) @ \
                world_to_body_dir(up_true, q)
            tilt = float(np.degrees(np.arctan2(uc[0], uc[1])))
            assert abs(tilt) < 1.0, (yaw, pitch, tc, tilt)


def _fallback_expected(pts, anchors, imu, axis_map, start=0.0):
    """Direct `apply_absolute_aim` with the raw-median fallback up.

    Mirrors `_apply_world_aim_anchors`' fallback sourcing (first-30-s
    accel median, reordered [-gx, gy, gz], normalised) so a test can
    assert the integration took the fallback branch, not coverage.
    """
    from steadycut.framing.subject_coords import (apply_absolute_aim,
                                                  body_attitudes)
    t_stamps, q_w = body_attitudes(imu.time_s, imu.gyro, axis_map)
    times = np.asarray(imu.time_s, float)
    m = (times >= times[0]) & (times < times[0] + 30.0)
    g_median = np.median(np.asarray(imu.accel, float)[m], axis=0)
    cols = [axis_map.pitch[0], axis_map.yaw[0], axis_map.roll[0]]
    gx, gy, gz = (float(g_median[c]) for c in cols)
    up = np.array([-gx, gy, gz])
    up /= float(np.linalg.norm(up))
    out, covered = apply_absolute_aim(
        pts, [(t + start, y, p) for t, y, p in anchors],
        t_stamps, q_w, time_offset=start, gravity_up_world=up)
    return out, covered, up


def test_coverage_gravity_fallback_empty_window():
    """Coverage window outside the IMU span: None, then fallback.

    Anchors at t=100..104 s against a 4 s IMU: the coverage window
    holds no sample on the attitude-stamp clock, so
    `_coverage_gravity_up_world` returns None and the integration
    levels with the first-30-s raw-median fallback -- asserted by
    exact equality with the direct fallback computation.
    """
    from types import SimpleNamespace

    from steadycut.framing.subject_coords import body_attitudes
    from steadycut.steadycut import (_apply_world_aim_anchors,
                                     _coverage_gravity_up_world)
    from steadycut.testing.synthetic_profile import AXIS

    t = np.arange(0.0, 4.0, 0.005)
    gyro = np.zeros((len(t), 3))
    body = np.array([0.2, 0.95, 0.1])
    body = body / np.linalg.norm(body) * 9.81
    acc = np.zeros((len(t), 3))
    acc[:, AXIS.pitch[0]] = -body[0]
    acc[:, AXIS.yaw[0]] = body[1]
    acc[:, AXIS.roll[0]] = body[2]
    imu = SimpleNamespace(time_s=t, gyro=gyro, accel=acc, battery=None)
    t_stamps, q_w = body_attitudes(t, gyro, AXIS)
    cols = [AXIS.pitch[0], AXIS.yaw[0], AXIS.roll[0]]
    anchors = [(100.0, 30.0, 0.0), (104.0, 30.0, 0.0)]
    assert _coverage_gravity_up_world(
        imu, cols, t_stamps, q_w, anchors, 0.0) is None
    pts = [ControlPoint(tt, 0.0, 0.0, 0.0)
           for tt in (100.5, 102.0, 103.5)]
    out, n, cov, covered = _apply_world_aim_anchors(
        list(pts), anchors, imu, AXIS, 0.0)
    exp, exp_cov, _up = _fallback_expected(list(pts), anchors, imu, AXIS)
    assert cov == (100.0, 104.0) and covered == exp_cov
    for got, want in zip(out, exp):
        assert (got.yaw, got.pitch, got.roll) == \
               (want.yaw, want.pitch, want.roll)


def test_coverage_gravity_fallback_cancelling_vectors():
    """Rotating head, constant body accel: vectors cancel -> None.

    Yaw rate 90 deg/s for a full turn with the accel constant in
    BODY (the construction the None branch exists for): the
    WORLD-expressed vectors make a full circle in the plane
    perpendicular to the yaw axis (body vector x-dominant, so the
    circle does not pass near a pole), their median norm
    collapses below 0.5, `_coverage_gravity_up_world` returns None
    and the integration falls back to the raw median (exact
    equality with the direct fallback computation).
    """
    from types import SimpleNamespace

    from steadycut.framing.subject_coords import body_attitudes
    from steadycut.steadycut import (_apply_world_aim_anchors,
                                     _coverage_gravity_up_world)
    from steadycut.testing.synthetic_profile import AXIS

    t = np.arange(0.0, 4.0, 0.005)
    gyro = np.zeros((len(t), 3))
    # AXIS yaw = (1, -1): body yaw rate -90 deg/s via raw col1 = +90.
    gyro[:, AXIS.yaw[0]] = -90.0 * AXIS.yaw[1]
    body = np.array([0.95, 0.2, 0.1])
    body = body / np.linalg.norm(body) * 9.81
    acc = np.zeros((len(t), 3))
    acc[:, AXIS.pitch[0]] = -body[0]
    acc[:, AXIS.yaw[0]] = body[1]
    acc[:, AXIS.roll[0]] = body[2]
    imu = SimpleNamespace(time_s=t, gyro=gyro, accel=acc, battery=None)
    t_stamps, q_w = body_attitudes(t, gyro, AXIS)
    cols = [AXIS.pitch[0], AXIS.yaw[0], AXIS.roll[0]]
    anchors = [(0.0, 30.0, 0.0), (4.0, 30.0, 0.0)]
    assert _coverage_gravity_up_world(
        imu, cols, t_stamps, q_w, anchors, 0.0) is None
    pts = [ControlPoint(tt, 0.0, 0.0, 0.0) for tt in (0.5, 2.0, 3.5)]
    out, n, cov, covered = _apply_world_aim_anchors(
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
    WORLD up, inverted through the levelconv convention
    (-gx, gy, gz) -- the frame the sourcing claims. Recovery must be
    exact (<1 deg tilt at covered points, recovered up <1 deg from
    the true up). Pitch-only motion (the gate above) is blind to the
    frame choice: pitch rotation commutes with the x-sign difference
    between the levelconv pattern and the axis-map signed pattern.
    Under yaw+roll the axis-map-pattern variant recovers a wrong up
    (tens of degrees off) and fails this gate -- that variant is the
    mutant this test exists to exclude, because on real footage it
    disagrees with the validated base-path levelling by a median
    52-77 deg of roll (see `_coverage_gravity_up_world`).
    """
    from types import SimpleNamespace

    from steadycut.framing.subject_coords import (
        body_attitudes, sample_attitude, view_matrix,
        world_to_body_dir)
    from steadycut.steadycut import (_coverage_gravity_up_world,
                                     apply_absolute_aim_track)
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
    acc = np.zeros((len(t), 3))
    acc[:, AXIS.pitch[0]] = -body[:, 0]
    acc[:, AXIS.yaw[0]] = body[:, 1]
    acc[:, AXIS.roll[0]] = body[:, 2]
    imu = SimpleNamespace(time_s=t, gyro=gyro, accel=acc,
                          battery=None)
    cols = [AXIS.pitch[0], AXIS.yaw[0], AXIS.roll[0]]
    rec = _coverage_gravity_up_world(
        imu, cols, t_stamps, q_w, [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0)], 0.0)
    assert rec is not None
    ang = float(np.degrees(np.arccos(np.clip(rec @ up_true, -1, 1))))
    assert ang < 1.0, ang
    pts = [ControlPoint(tt, 0.0, 0.0, 0.0) for tt in
           (0.5, 1.5, 2.5, 3.5)]
    for yaw, pitch in ((0.0, 0.0), (45.0, 0.0), (45.0, 30.0),
                       (-90.0, 10.0), (120.0, -20.0)):
        tp = tmp_path / "anchors.json"
        tp.write_text(json.dumps(
            [[0.0, yaw, pitch], [4.0, yaw, pitch]]))
        out, _n, _cov, _covered = apply_absolute_aim_track(
            list(pts), str(tp), imu, AXIS, 0.0)
        for pt in out:
            q = sample_attitude(t_stamps, q_w, pt.t)
            uc = view_matrix(pt.yaw, pt.pitch, pt.roll) @ \
                world_to_body_dir(up_true, q)
            tilt = float(np.degrees(np.arctan2(uc[0], uc[1])))
            assert abs(tilt) < 1.0, (yaw, pitch, pt.t, tilt)


def test_apply_absolute_aim_track_gravity_combined_pitch_roll(tmp_path):
    """CLI sourcing, combined pitch+roll: the up must come from the
    accel vector, not from scalar tilts.

    Static body (zero gyro), so WORLD is the body frame at the
    first sample and at every sample. Ground truth is stated from
    the accel vector itself, independently of the sourcing code:
    the reordered body accel is `(-ux, uy, uz) * 9.81` for the
    world up `(ux, uy, uz)` below -- x negated exactly as the
    roll-only fixture above settles it, y/z unchanged exactly as
    the pitch-only fixture settles them. Inverting
    `tilt_from_gravity`'s own definitions
    (`roll = atan2(ux, uy)`, `pitch = atan2(uz, hypot(ux, uy))`)
    gives `up = (cos p sin r, cos p cos r, sin p)` for tilts
    `(p, r)`. Reconstructing that up from those tilts,
    `view_matrix(0, -p, r).T @ (0, 1, 0) =
    (sin r, cos p cos r, sin p cos r)`, is exact only when pitch
    or roll is zero, so it must FAIL this gate when both are
    nonzero: worst gravity tilt over aim yaw 0/30/45/90 at aim
    pitch 0/30 is 1.87 deg for roll 20 / pitch 15, 16.86 deg for
    roll 30 / pitch 30 and 26.61 deg for roll 66 / pitch 10. The
    direct `normalize(-gx, gy, gz)` sourcing must be at 0.000 deg
    in every case (gate 0.5).

    Limits, as in the pitched-origin gate: constant accel +
    static body, so the first-30s median is one vector throughout
    and head motion inside the window is not exercised.
    """
    from steadycut.framing.subject_coords import (
        _quat_to_mat, apply_absolute_aim, body_attitudes, sample_attitude,
        view_matrix)
    from steadycut.stabilization.level import tilt_from_gravity
    from steadycut.steadycut import apply_absolute_aim_track
    from steadycut.testing.synthetic_profile import AXIS
    t = np.arange(4000) / 1000.0
    # (roll_tilt, pitch_tilt, old-Euler worst tilt over the aims)
    cases = [(20.0, 15.0, 1.87), (30.0, 30.0, 16.86), (66.0, 10.0, 26.61)]
    track = tmp_path / "aim.json"
    pts = [ControlPoint(t=float(x), yaw=0.0, pitch=0.0, roll=0.0)
           for x in t[::500]]
    for roll_deg, pitch_deg, old_worst in cases:
        r, p = np.radians(roll_deg), np.radians(pitch_deg)
        up_gravity_w = np.array([np.cos(p) * np.sin(r),
                                 np.cos(p) * np.cos(r), np.sin(p)])
        cols = [AXIS.pitch[0], AXIS.yaw[0], AXIS.roll[0]]
        body_accel = np.array([-up_gravity_w[0], up_gravity_w[1],
                               up_gravity_w[2]]) * 9.81
        raw = np.zeros(3)
        for c, v in zip(cols, body_accel):
            raw[c] = v
        pitch_tilt, roll_tilt = tilt_from_gravity(raw, AXIS)
        assert pitch_tilt == pytest.approx(pitch_deg)
        assert roll_tilt == pytest.approx(roll_deg)
        imu = Telemetry(time_s=t, gyro=np.zeros((len(t), 3)),
                        accel=np.tile(raw, (len(t), 1)), model="synthetic")
        t_s, q_w = body_attitudes(t, imu.gyro, AXIS)

        def max_tilt(out):
            worst = 0.0
            for q in out:
                vw = view_matrix(q.yaw, q.pitch, q.roll) @ _quat_to_mat(
                    sample_attitude(t_s, q_w, q.t)).T
                u = vw @ up_gravity_w
                worst = max(worst, abs(float(
                    np.degrees(np.arctan2(u[0], u[1])))))
            return worst

        up_old = view_matrix(0.0, -pitch_tilt, roll_tilt).T @ \
            np.array([0.0, 1.0, 0.0])
        tilt_old_worst = 0.0
        for aim_yaw in (0.0, 30.0, 45.0, 90.0):
            for aim_pitch in (0.0, 30.0):
                anchors = [(0.0, aim_yaw, aim_pitch),
                           (4.0, aim_yaw, aim_pitch)]
                track.write_text(json.dumps(
                    [[0.0, aim_yaw, aim_pitch], [4.0, aim_yaw, aim_pitch]]))
                out, _n, _cov, _covered = apply_absolute_aim_track(
                    pts, track, imu, AXIS, 0.0)
                tilt_new = max_tilt(out)
                print(f"\nroll {roll_deg:.0f}/pitch {pitch_deg:.0f} "
                      f"aim {aim_yaw:.0f}/{aim_pitch:.0f}: gravity tilt "
                      f"new {tilt_new:.3f} deg")
                assert tilt_new < 0.5, (
                    f"roll {roll_deg:.0f}/pitch {pitch_deg:.0f} aim "
                    f"{aim_yaw:.0f}/{aim_pitch:.0f}: gravity tilt "
                    f"{tilt_new:+.3f}")
                old, _c = apply_absolute_aim(
                    pts, anchors, t_s, q_w, gravity_up_world=up_old)
                tilt_old_worst = max(tilt_old_worst, max_tilt(old))
        print(f"roll {roll_deg:.0f}/pitch {pitch_deg:.0f}: old-Euler "
              f"worst tilt {tilt_old_worst:.2f} deg")
        assert tilt_old_worst == pytest.approx(old_worst, abs=0.05), (
            f"roll {roll_deg:.0f}/pitch {pitch_deg:.0f}: old-Euler "
            f"worst tilt {tilt_old_worst:.2f} deg, expected "
            f"{old_worst:.2f} deg")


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
    from steadycut.steadycut import apply_absolute_aim_track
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
        pts, n, _cov, _covered = apply_absolute_aim_track(base, track, imu, AXIS, OFFSET_MS)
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
