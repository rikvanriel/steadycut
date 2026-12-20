"""Shift-lens framing: level axis + crop shift (subject-track serving).

Synthetic pins through real ffmpeg, plus plan geometry. The slot
transform rotates the banked basis about camera-right to a level
forward axis (right vector retained, Euler yaw'/roll' re-solved):
a right-axis rotation preserves every vector's camera-x
component, so a gravity-levelled banked slot stays levelled at
any roll. The earlier retained-Euler transform (pitch -> 0 at
retained yaw/roll) preserved the sphere-equator chord it was
pinned against but rotated the GRAVITY horizon by tens of
degrees at large roll; the horizon pins here measure the
gravity horizon (a great circle perpendicular to a levelled
gravity direction), not the equator chord.
"""
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from steadycut.framing.subject_coords import view_matrix, yaw_pitch_to_dir
from steadycut.render.reframe import (
    ControlPoint,
    _level_angle_deg,
    build_command_file,
    build_crop_command_file,
    plan_shift_lens,
    render,
    shift_lens_feet_alpha,
    shift_lens_offsets,
    shift_lens_slot,
)
from steadycut.steadycut import shift_lens_enabled

SIZE = (960, 720)
FOV = 120.0
FX = (SIZE[0] / 2.0) / math.tan(math.radians(FOV) / 2.0)
FY = (SIZE[1] / 2.0) / math.tan(math.radians(FOV * SIZE[1] / SIZE[0]) / 2.0)


def _pt(yaw, pitch, roll, t=0.0):
    return ControlPoint(t=t, yaw=yaw, pitch=pitch, roll=roll, fov=FOV)


def _short_level_angle_deg(pitch, roll):
    """Independent short-way levelling angle atan(-sin p / (cos r cos p)).

    The (-90, 90] representative of the two solutions modulo 180 deg:
    the long-way atan2 representative exceeds 90 deg when cos(roll) < 0
    and puts the original axis behind the new camera (c_z < 0).
    """
    p = math.radians(pitch)
    r = math.radians(roll)
    denom = math.cos(r) * math.cos(p)
    if denom == 0.0:
        return math.copysign(90.0, -math.sin(p)) if math.sin(p) else 0.0
    return math.degrees(math.atan(-math.sin(p) / denom))


# ---------------------------------------------------------------- sphere
def _sphere(tmp, dots, name="sphere.mp4", dot_r2=16):
    """Equirectangular test sphere: sky/ground horizon at the equator,
    dark verticals every 30 deg of azimuth, bright dots planted."""
    w, h = 720, 360
    img = np.full((h, w), 180, np.uint8)
    img[h // 2:, :] = 60
    for az in range(-180, 180, 30):
        x = int((az + 180) / 360 * w)
        img[:, x - 1:x + 2] = 0
    for yaw, pitch in dots:
        bx = int((yaw + 180) / 360 * w)
        by = int((90 - pitch) / 180 * h)
        yy, xx = np.ogrid[:h, :w]
        img[(xx - bx) ** 2 + (yy - by) ** 2 <= dot_r2] = 255
    src = Path(tmp) / name
    frames = np.stack([img] * 10)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt",
         "gray", "-s", f"{w}x{h}", "-r", "10", "-i", "-", "-c:v",
         "libx264", "-crf", "0", "-pix_fmt", "yuv420p", str(src)],
        input=frames.tobytes(), check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return src


def _gravity_sphere(tmp, gbody, name="gsphere.mp4"):
    """Equirect sphere shaded by a gravity direction in body coords.

    Sky where d . gbody > 0, ground below: the horizon is the great
    circle perpendicular to `gbody` (the gravity horizon for a
    slot levelled against that gravity), not the sphere equator.
    """
    w, h = 720, 360
    az = (np.arange(w) + 0.5) / w * 360.0 - 180.0
    el = 90.0 - (np.arange(h) + 0.5) / h * 180.0
    dirs = yaw_pitch_to_dir(az[None, :], el[:, None])
    img = np.where(dirs @ np.asarray(gbody, float) > 0, 180, 60)
    img = img.astype(np.uint8)
    src = Path(tmp) / name
    frames = np.stack([img] * 10)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt",
         "gray", "-s", f"{w}x{h}", "-r", "10", "-i", "-", "-c:v",
         "libx264", "-crf", "0", "-pix_fmt", "yuv420p", str(src)],
        input=frames.tobytes(), check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return src


def _render(tmp, src, pt, name, shift=False):
    out = Path(tmp) / name
    render(src, out, [pt], size=SIZE, input_projection="equirect",
           input_fov=360.0, dual_stream=False, start=0.0, duration=0.2,
           preset="ultrafast", shift_lens=shift)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out), "-vf", "format=gray",
         "-frames:v", "1", "-f", "rawvideo", "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw[:SIZE[0] * SIZE[1]], np.uint8).astype(
        float).reshape(SIZE[1], SIZE[0])


def _predict(pt, yaw, pitch, shift):
    """Analytic pixel of a planted direction (search centre only)."""
    d = yaw_pitch_to_dir(yaw, pitch)
    if not shift:
        c = view_matrix(pt.yaw, pt.pitch, pt.roll) @ d
        return (SIZE[0] / 2 + FX * c[0] / c[2],
                SIZE[1] / 2 - FY * c[1] / c[2])
    plan = plan_shift_lens([pt], SIZE)
    q = plan.points[0]
    wc, hc = plan.canvas_size
    fx_c = (wc / 2) / math.tan(math.radians(q.fov) / 2)
    fy_c = (hc / 2) / math.tan(math.radians(plan.canvas_v_fov) / 2)
    c = view_matrix(q.yaw, q.pitch, q.roll) @ d
    _, x0, y0 = plan.crop_origins[0]
    return (wc / 2 + fx_c * c[0] / c[2] - x0,
            hc / 2 - fy_c * c[1] / c[2] - y0)


def _find_dot(img, pred):
    x0, y0 = int(round(pred[0])), int(round(pred[1]))
    win = img[max(0, y0 - 45):y0 + 46, max(0, x0 - 45):x0 + 46]
    if win.size == 0:
        return None
    n, _lab, stats, cents = cv2.connectedComponentsWithStats(
        (win > 210).astype(np.uint8), 8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (cents[i][0] + max(0, x0 - 45), cents[i][1] + max(0, y0 - 45))


def _dot_bbox(img):
    """(w, h) of the largest bright component in the whole frame."""
    n, _lab, stats, _cents = cv2.connectedComponentsWithStats(
        (img > 210).astype(np.uint8), 8)
    assert n >= 2, "planted dot not found"
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return int(stats[i, cv2.CC_STAT_WIDTH]), int(
        stats[i, cv2.CC_STAT_HEIGHT])


def _gravity_horizon(img):
    """(tilt_deg, centre_row) of the horizon line, soft-edge tolerant.

    Per-bin median profiles with the crossing taken as the
    interpolated 120-level row of a multi-row transition
    (profile above 140 a few rows up, below 100 a few rows down):
    at extreme slots the equirect resampling softens the horizon
    edge over ~10 rows, which a sharp single-row detector
    misses entirely. Line fit with iterative outlier rejection.
    """
    h, w = img.shape
    bx, by = [], []
    for i in range(24):
        prof = np.median(img[:, i * w // 24:(i + 1) * w // 24], axis=1)
        r = next((r for r in range(6, h - 7)
                  if prof[r - 3] > 140 and prof[r] < 120 < prof[r - 1]
                  and prof[r + 3] < 100), None)
        if r is None:
            continue
        frac = (prof[r - 1] - 120) / (prof[r - 1] - prof[r])
        bx.append((i + 0.5) * w / 24)
        by.append(r - 1 + frac)
    bx = np.array(bx)
    by = np.array(by)
    assert len(bx) >= 12, f"only {len(bx)} horizon bins crossed"
    slope = (np.median(by[-6:]) - np.median(by[:6])) / (bx[-1] - bx[0])
    for _ in range(3):
        inter = np.median(by - slope * bx)
        m = np.abs(by - (slope * bx + inter)) < 4
        A = np.vstack([bx[m], np.ones(int(m.sum()))]).T
        slope, inter = np.linalg.lstsq(A, by[m], rcond=None)[0]
    # Centre row by gradient centroid in the centre strip: the
    # threshold-crossing intercept inherits the soft edge's
    # asymmetric bias at extreme slots (several px at the
    # large pitch+roll slot), while the gradient centroid of a
    # symmetric blur is unbiased.
    prof = np.median(img[:, w // 2 - 100:w // 2 + 100], axis=1)
    grad = np.clip(-np.diff(prof), 0.0, None)
    r0 = int(np.argmax(grad))
    lo, hi = max(0, r0 - 15), min(len(grad), r0 + 16)
    rows = np.arange(lo, hi) + 0.5
    centre_row = float(np.sum(rows * grad[lo:hi]) / np.sum(grad[lo:hi]))
    return math.degrees(math.atan(slope)), centre_row


def _keystone(img, pt, shift):
    """(lean_R - lean_L)/2 from dot pairs on verticals at yaw +/- 30 deg."""
    leans = []
    for s in (-1, 1):
        a = _find_dot(img, _predict(pt, pt.yaw + s * 30, pt.pitch + 20, shift))
        b = _find_dot(img, _predict(pt, pt.yaw + s * 30, pt.pitch - 20, shift))
        assert a is not None and b is not None, "planted dot not found"
        leans.append(math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])))
    return (leans[1] - leans[0]) / 2.0, leans


# ------------------------------------------------------------------ plan
def test_slot_right_retained_forward_levelled():
    """Full alpha: pitch' = 0, camera-right retained, yaw'/roll' re-solved.

    At zero roll the rotation reduces to the retained slot
    (yaw'/roll' unchanged); at large roll yaw' differs from
    banked yaw and roll' from banked roll, while the right row
    of the view matrix is bit-for-bit the banked right row (up
    to fp) and the Euler triple reconstructs the rotated basis.
    """
    pt = _pt(yaw=-151.0, pitch=-15.0, roll=18.0)
    plan = plan_shift_lens([pt], SIZE)
    q = plan.points[0]
    assert plan.alphas[0] == 1.0
    assert q.pitch == pytest.approx(0.0, abs=1e-9)
    assert q.t == pt.t
    np.testing.assert_allclose(
        view_matrix(q.yaw, q.pitch, q.roll)[0],
        view_matrix(pt.yaw, pt.pitch, pt.roll)[0], atol=1e-12)

    # zero roll: the level rotation is -pitch about right, which
    # retains yaw and roll (both already level-compatible)
    pt0 = _pt(yaw=10.0, pitch=-38.0, roll=0.0)
    y2, p2, r2 = shift_lens_slot(pt0, 1.0)
    assert (y2, r2) == pytest.approx((10.0, 0.0), abs=1e-9)
    assert p2 == pytest.approx(0.0, abs=1e-9)

    # large pitch+roll slot: yaw'/roll' both move, pitch' is 0
    pt8 = _pt(yaw=-155.6, pitch=-37.6, roll=-72.4)
    y8, p8, r8 = shift_lens_slot(pt8, 1.0)
    assert p8 == pytest.approx(0.0, abs=1e-9)
    assert abs((y8 - pt8.yaw + 180.0) % 360.0 - 180.0) > 10.0
    assert abs((r8 - pt8.roll + 180.0) % 360.0 - 180.0) > 10.0


def test_slot_reconstruction_grid():
    """shift_lens_slot reconstructs the right-axis-rotated basis.

    Grid over the serving range at alpha 0 / 0.5 / 1: the Euler
    triple's view matrix equals Rx(alpha*angle) @ banked, the
    right row is retained at every alpha, and alpha=0 returns
    the banked triple unchanged.
    """
    for yaw in (-170.0, -51.0, 0.0, 37.0, 120.0):
        for pitch in (-60.0, -37.6, -15.0, 0.0, 20.0, 45.0):
            for roll in (-120.0, -72.4, -12.0, 0.0, 35.0, 90.0, 170.0):
                pt = _pt(yaw, pitch, roll)
                banked = view_matrix(yaw, pitch, roll)
                for a in (0.0, 0.5, 1.0):
                    y2, p2, r2 = shift_lens_slot(pt, a)
                    got = view_matrix(y2, p2, r2)
                    th = math.radians(
                        a * _short_level_angle_deg(pitch, roll))
                    rx = np.array([[1.0, 0.0, 0.0],
                                   [0.0, math.cos(th), -math.sin(th)],
                                   [0.0, math.sin(th), math.cos(th)]])
                    np.testing.assert_allclose(got, rx @ banked,
                                               atol=1e-12)
                    np.testing.assert_allclose(got[0], banked[0],
                                               atol=1e-12)
                assert shift_lens_slot(pt, 0.0) == (yaw, pitch, roll)


def test_short_way_levelling_beyond_90_roll():
    """|roll| > 90: short-way angle, c_z > 0, gravity-x kept.

    The levelling equation tan(theta) = -sin(pitch) / (cos(roll) *
    cos(pitch)) has two solutions modulo 360 deg, 180 deg apart; the
    long-way atan2 representative exceeds 90 deg when cos(roll) < 0
    (e.g. 143.9 deg at pitch -20, roll 120) and swings the forward
    axis through the nadir to the opposite horizontal direction
    (c_z < 0), so the shift cap applies a partial rotation the wrong
    way (plan pitch -35.0 at that triple, -78.7 at roll 170). The
    short-way representative in (-90, 90] gives the same pitch' = 0
    at full alpha and the same gravity-x preservation (any rotation
    about camera-right preserves camera-x) with c_z = cos(theta) >
    0. The plan caps the applied rotation at 20 deg, so at these
    triples alpha < 1 and pitch' is the corresponding residual
    between the banked pitch and 0.

    Continuity across |roll| = 90 is modulo 180 deg: the (-90, 90]
    representative wraps there (+87.3 deg just below roll 90 to
    -87.3 deg just above it at pitch -20), the same levelling
    direction modulo the 180 deg ambiguity, with c_z > 0 on both
    sides; theta itself does not flip sign between roll +91 and
    roll -91 (both -87.3 deg at pitch -20).
    """
    for pitch, roll in [(-20.0, 120.0), (-20.0, 170.0), (-20.0, -120.0),
                        (20.0, 120.0), (-37.6, -120.0)]:
        pt = _pt(10.0, pitch, roll)
        th = _level_angle_deg(pt)
        assert -90.0 < th <= 90.0, (pitch, roll, th)
        assert th == pytest.approx(
            _short_level_angle_deg(pitch, roll), abs=1e-12)
        plan = plan_shift_lens([pt], SIZE)
        assert plan.alphas[0] == pytest.approx(
            min(1.0, 20.0 / abs(th)) if th else 1.0, abs=1e-6), (
            pitch, roll, plan.alphas)
        assert abs(plan.alphas[0] * th) <= 20.0 + 1e-6, (pitch, roll)
        q = plan.points[0]
        assert abs(q.pitch) <= abs(pitch), (pitch, roll, q.pitch)
        # original axis stays in front of the new camera
        f = yaw_pitch_to_dir(10.0, pitch)
        c = view_matrix(q.yaw, q.pitch, q.roll) @ f
        assert c[2] > 0.0, (pitch, roll, c)
        # gravity-x preservation: levelled banked gravity stays levelled
        g_body = view_matrix(10.0, pitch, roll).T @ np.array(
            [0.0, 1.0, 0.0])
        m_new = view_matrix(q.yaw, q.pitch, q.roll)
        assert (m_new @ g_body)[0] == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(m_new[0], view_matrix(
            10.0, pitch, roll)[0], atol=1e-12)

    # modulo-180 continuity across roll = +/-90, and no sign flip
    # between the +91 and -91 representatives
    for sign in (1.0, -1.0):
        th_below = _level_angle_deg(_pt(10.0, -20.0, sign * 89.0))
        th_above = _level_angle_deg(_pt(10.0, -20.0, sign * 91.0))
        assert -90.0 < th_below <= 90.0 and -90.0 < th_above <= 90.0
        diff_mod180 = (th_above - th_below + 90.0) % 180.0 - 90.0
        assert abs(diff_mod180) < 6.0, (sign, th_below, th_above)
        assert math.cos(math.radians(th_below)) > 0.0
        assert math.cos(math.radians(th_above)) > 0.0
    assert _level_angle_deg(_pt(10.0, -20.0, 91.0)) == pytest.approx(
        _level_angle_deg(_pt(10.0, -20.0, -91.0)), abs=1e-12)


def test_axis_offset_matches_independent_projection():
    """Crop origins place the original axis at the output centre.

    Independent recomputation from the plan's own slot matrix:
    dx is identically 0 at every roll (right-axis rotation --
    no roll coupling into crop x) and dy = fy*tan(theta) with
    theta the levelling angle. The gravity-x invariance is
    analytic here: for a gravity direction levelled in the
    banked slot (camera-x component 0), the shifted slot's
    gravity x-component is still 0, so the gravity horizon
    keeps its banked (level) tilt at ANY roll -- while a retained-Euler slot (pitch ->
    0, yaw/roll retained)
    tilts
    it by degrees at the large-roll triples (the fail-old half
    of the pin; the through-ffmpeg half is
    test_gravity_horizon_tilt_through_ffmpeg). Horizon tilt is
    the pinhole line slope atan((fy/fx) * gx/gy) of the gravity
    plane's image line.
    """
    for yaw, pitch, roll in [(7, -15, 0), (-51, -38, 18), (37, -25, -12),
                             (-155.6, -37.6, -72.4), (0, -30, 35)]:
        pt = _pt(yaw, pitch, roll)
        plan = plan_shift_lens([pt], SIZE)
        wc, hc = plan.canvas_size
        _, x0, y0 = plan.crop_origins[0]
        dx, dy = shift_lens_offsets(pt, SIZE, plan.alphas[0])
        assert x0 == (wc - SIZE[0]) / 2.0 + dx
        assert y0 == (hc - SIZE[1]) / 2.0 + dy
        assert dx == 0.0
        # independent recomputation from the plan slot composition
        q = plan.points[0]
        f = yaw_pitch_to_dir(yaw, pitch)
        c = view_matrix(q.yaw, q.pitch, q.roll) @ f
        assert dx == pytest.approx(FX * c[0] / c[2], abs=1e-9)
        assert dy == pytest.approx(-FY * c[1] / c[2], rel=1e-9)
        theta = math.radians(
            plan.alphas[0] * _short_level_angle_deg(pitch, roll))
        if math.cos(theta) > 1e-9:
            assert dy == pytest.approx(FY * math.tan(theta), rel=1e-9)
        # gravity-x invariance (analytic): levelled banked gravity
        # stays levelled; retained-Euler tilts it at large roll
        m_banked = view_matrix(yaw, pitch, roll)
        g_body = m_banked.T @ np.array([0.0, 1.0, 0.0])
        m_new = view_matrix(q.yaw, q.pitch, q.roll)
        assert (m_new @ g_body)[0] == pytest.approx(0.0, abs=1e-12)

        def slope(m, g_body=g_body):
            gc = m @ g_body
            return math.degrees(math.atan((FY / FX) * gc[0] / gc[1]))
        assert slope(m_new) == pytest.approx(slope(m_banked), abs=1e-9)
        if abs(roll) >= 35.0:
            old = view_matrix(yaw, 0.0, roll)
            assert abs(slope(old) - slope(m_banked)) > 0.5
        # analytic keystone thirds under the plan slot (pitch' = 0
        # at full alpha): verticals at yaw +/- 30 lean together, so
        # (lean_R - lean_L)/2 is 0; skipped where a dot leaves the
        # front hemisphere (large pitch+roll under the capped plan).
        if plan.alphas[0] == 1.0:
            leans = []
            ok = True
            for s in (-1, 1):
                pair = []
                for e in (20, -20):
                    d = yaw_pitch_to_dir(yaw + s * 30, pitch + e)
                    cc = m_new @ d
                    if cc[2] <= 0:
                        ok = False
                        break
                    pair.append((FX * cc[0] / cc[2], -FY * cc[1] / cc[2]))
                if not ok:
                    break
                leans.append(math.degrees(math.atan2(
                    pair[1][0] - pair[0][0], pair[1][1] - pair[0][1])))
            if ok:
                assert (leans[1] - leans[0]) / 2.0 == pytest.approx(
                    0.0, abs=1e-6), (yaw, pitch, roll, leans)


def test_zero_roll_y0_is_the_tan_formula():
    """At zero roll, y0 = (Hc-H)/2 - fy*tan(alpha*pitch) exactly."""
    for pitch in (-15.0, -38.0, 20.0):
        pt = _pt(10.0, pitch, 0.0)
        plan = plan_shift_lens([pt], SIZE)
        _, x0, y0 = plan.crop_origins[0]
        wc, hc = plan.canvas_size
        assert y0 == pytest.approx(
            (hc - SIZE[1]) / 2.0
            - FY * math.tan(math.radians(plan.alphas[0] * pitch)),
            abs=1e-6)
        assert x0 == pytest.approx((wc - SIZE[0]) / 2.0, abs=1e-6)


def test_canvas_preserves_fx_and_fy():
    pt = _pt(-51, -38, 18)
    plan = plan_shift_lens([pt], SIZE)
    wc, hc = plan.canvas_size
    q = plan.points[0]
    fx_c = (wc / 2) / math.tan(math.radians(q.fov) / 2)
    fy_c = (hc / 2) / math.tan(math.radians(plan.canvas_v_fov) / 2)
    assert fx_c == pytest.approx(FX, rel=1e-9)
    assert fy_c == pytest.approx(FY, rel=1e-9)


def test_canvas_sized_from_max_shift_and_shift_capped():
    """Extreme pitch: alpha reduced so |alpha*theta| <= 20 deg."""
    pt = _pt(0.0, -80.0, 5.0)
    plan = plan_shift_lens([pt], SIZE)
    assert plan.alphas[0] < 1.0
    assert abs(plan.alphas[0] * _level_angle_deg(pt)) <= 20.0 + 1e-6
    dx, dy = shift_lens_offsets(pt, SIZE, plan.alphas[0])
    assert abs(dx) <= SIZE[0] and abs(dy) <= SIZE[1]
    wc, hc = plan.canvas_size
    assert wc == SIZE[0] + 2 * math.ceil(plan.max_shift_px[0])
    assert hc == SIZE[1] + 2 * math.ceil(plan.max_shift_px[1])
    _, x0, y0 = plan.crop_origins[0]
    assert 0 <= x0 <= wc - SIZE[0] and 0 <= y0 <= hc - SIZE[1]


def test_feet_guard_helper_synthetic():
    """Feet guard: close feet below a pitched axis stay in frame."""
    pitch, feet = -15.0, -55.0

    def row(alpha):
        return SIZE[1] / 2 - FY * (
            math.tan(math.radians(alpha * pitch + (feet - pitch)))
            - math.tan(math.radians(alpha * pitch)))
    assert row(0.0) <= SIZE[1] - 10 < row(1.0)  # in frame plain, out shifted
    a = shift_lens_feet_alpha(pitch, feet, FOV, *SIZE, alpha=1.0,
                              margin_px=10.0)
    assert 0.0 < a < 1.0

    assert row(a) <= SIZE[1] - 10 + 1e-6
    assert row(0.0) == pytest.approx(
        SIZE[1] / 2 - FY * math.tan(math.radians(feet - pitch)), abs=1e-9)
    # the plan applies the same reduction per point (margin 0 there:
    # serving has no measured feet, the guard is caller-opt-in)
    a0 = shift_lens_feet_alpha(pitch, feet, FOV, *SIZE, alpha=1.0)
    assert a < a0 <= 1.0
    pt = _pt(0.0, pitch, 0.0)
    plan = plan_shift_lens([pt], SIZE, feet_elevations=[feet])
    assert plan.alphas[0] == pytest.approx(a0, abs=1e-6)


def test_canvas_h_fov_carry_and_crop_commands():
    """Per-frame h_fov must carry the CANVAS fov, or the sendcmd
    refocals the enlarged canvas (x-only displacement).

    Under the right-axis rotation dx is identically 0, so the
    canvas width equals the output width and the canvas h_fov
    coincides with the output fov numerically; the carry is
    still stamped from that formula (not assumed), and pinned
    here against the emitted command file.
    """
    pt = _pt(-51, -38, 18)
    plan = plan_shift_lens([pt], SIZE)
    q = plan.points[0]
    wc, _hc = plan.canvas_size
    assert wc == SIZE[0]  # dx == 0 at every roll: no x enlargement
    expect = math.degrees(2 * math.atan2(wc, 2 * FX))
    assert q.fov == pytest.approx(expect, rel=1e-9)
    txt = build_command_file(plan.points)
    assert f"h_fov {expect:.4f}" in txt
    # crop commands drive BOTH axes at frame cadence
    origins = [(0.0, 10.0, 20.0), (2.0, 30.0, 60.0)]
    ctxt = build_crop_command_file(origins, fps=10.0)
    xs = [l for l in ctxt.splitlines() if " crop@view x " in l]
    ys = [l for l in ctxt.splitlines() if " crop@view y " in l]
    assert len(xs) == len(ys) == 21
    assert xs[0].endswith(" x 10;") and xs[-1].endswith(" x 30;")
    assert ys[0].endswith(" y 20;") and ys[-1].endswith(" y 60;")


def test_coverage_gates_alpha_inside_only():
    pts = [_pt(0, -15, 3, t=0.0), _pt(0, -15, 3, t=1.5),
           _pt(0, -15, 3, t=3.0)]
    plan = plan_shift_lens(pts, SIZE, coverage=(1.0, 2.0))
    assert plan.alphas == [0.0, 1.0, 0.0]
    assert plan.points[0].pitch == -15.0
    assert plan.points[1].pitch == pytest.approx(0.0, abs=1e-9)
    assert plan.points[2].pitch == -15.0
    wc, hc = plan.canvas_size
    assert plan.crop_origins[0][1] == pytest.approx(
        (wc - SIZE[0]) / 2.0, abs=1e-9)
    assert plan.crop_origins[0][2] == pytest.approx(
        (hc - SIZE[1]) / 2.0, abs=1e-9)


def test_coverage_taper_rides_alpha():
    """With a taper, alpha follows w(t) instead of stepping at coverage.

    Entry window [1.5, 2.0] and exit window (4.0, 4.5] at T = 0.5:
    mid-entry and mid-exit carry half alpha (pitch -15 keeps the
    20 deg cap inert at every weight here), the far ends of both
    windows carry none, and inside coverage alpha is full. Without
    `coverage_taper` the same points keep the hard gate above.
    """
    pts = [_pt(0, -15, 3, t=t)
           for t in (1.0, 1.5, 1.75, 2.0, 3.0, 4.0, 4.25, 4.5, 5.0)]
    plan = plan_shift_lens(pts, SIZE, coverage=(2.0, 4.0),
                           coverage_taper=(0.5, 0.5))
    assert plan.alphas == pytest.approx(
        [0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0])
    hard = plan_shift_lens(pts, SIZE, coverage=(2.0, 4.0))
    assert hard.alphas == pytest.approx(
        [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])


def test_applied_rotation_bounded_20deg_grid():
    """Standing invariant: |alpha*theta| <= 20 deg on a pitch/roll
    grid to 89 deg, and |dy| <= fy*tan(20deg) at the capped alpha.

    Pure geometry (no render): the cap must hold however far the
    slot pitches or rolls, since the delivered stretch at the
    axis grows as sec^2 of the applied rotation.
    """
    max_dy = FY * math.tan(math.radians(20.0))
    for pitch in (-89.0, -80.0, -63.0, -45.0, -38.0, -25.0, -20.0,
                  -10.0, 0.0, 10.0, 20.0, 38.0, 45.0, 63.0, 80.0, 89.0):
        for roll in (-89.0, -72.4, -45.0, -20.0, 0.0, 3.0, 18.0, 35.0,
                     72.0, 89.0):
            pt = _pt(0.0, pitch, roll)
            th = _level_angle_deg(pt)
            plan = plan_shift_lens([pt], SIZE)
            assert abs(plan.alphas[0] * th) <= 20.0 + 1e-6, (
                pitch, roll, plan.alphas[0], th)
            _dx, dy = shift_lens_offsets(pt, SIZE, plan.alphas[0])
            assert abs(dy) <= max_dy + 1e-6, (pitch, roll, dy)


# ------------------------------------------------------------- through ffmpeg
def test_keystone_vanishes_through_ffmpeg(tmp_path):
    """Banked pitched keystone (>3 deg at these triples) -> level (<=0.75 deg).

    Includes a roll-35 triple in the analytic pin
    (test_axis_offset_matches_independent_projection): there the
    lower keystone dot leaves the cropped frame, so no
    through-ffmpeg dot exists; analytically the levelling
    rotation about camera-right brings Euler pitch' to 0, so
    the thirds keystone vanishes exactly (a rotation by
    -pitch about right would leave pitch' ~-4.5 deg and a
    ~2.5 deg thirds keystone at that triple).
    """
    for yaw, pitch, roll in [(7, -15, 0), (37, -25, -12)]:
        pt = _pt(yaw, pitch, roll)
        dots = [(yaw + s * 30, pitch + e) for s in (-1, 1) for e in (20, -20)]
        src = _sphere(tmp_path, dots)
        ks_banked, _ = _keystone(_render(tmp_path, src, pt, "b.mp4"), pt, False)
        ks_shift, leans = _keystone(
            _render(tmp_path, src, pt, "s.mp4", shift=True), pt, True)
        assert abs(ks_banked) > 3.0, (yaw, pitch, roll, ks_banked)
        # at full alpha the thirds keystone vanishes; past the
        # 20-degree cap the residual pitch (theta - 20 deg) leaves
        # a reduced lean instead (theta ~= 25.5 deg at the second
        # triple, measured ~2.5 deg against ~11.6 banked)
        theta = abs(_level_angle_deg(pt))
        tol = 0.75 if theta <= 20.0 else 3.0
        assert abs(ks_shift) <= tol, (yaw, pitch, roll, ks_shift)
        # common-mode lean from the retained right vector: both
        # sides lean together, no differential rotation (past the
        # cap the residual pitch is itself differential, so the
        # lean difference is the ks asserted above)
        if theta <= 20.0:
            assert leans[0] == pytest.approx(leans[1], abs=1.5)


def test_gravity_horizon_tilt_through_ffmpeg(tmp_path):
    """Gravity-horizon tilt shift-vs-banked <= 0.5 deg at large roll.

    The test sphere's horizon is the great circle perpendicular
    to a gravity direction that is LEVEL in the banked slot
    (gravity in banked camera coords = (0, 1, 0): the sphere is
    shaded by g_body = M_banked^T (0,1,0), so the banked render's
    horizon is level by construction). The shifted render must
    keep it level: a rotation about camera-right preserves the
    gravity x-component (0), so the horizon stays horizontal at
    any roll. The retained-Euler transform this replaces tilted
    the same horizon by 2.2-5.1 deg at the nonzero-roll triples
    here (0 at zero roll; 19 deg at
    a large pitch+roll slot under its gravity ratio; see
    the analytic pin in
    test_axis_offset_matches_independent_projection) while
    leaving the sphere-equator chord unchanged -- that chord is
    not measured here. Also pins composition: the horizon
    centre row is preserved vs banked within 2 px.
    """
    for yaw, pitch, roll in [(7, -15, 0), (-51, -25, 18), (0, -30, 35),
                             (-155.6, -37.6, -72.4), (0, -20, 120),
                             (0, -20, 170), (0, -20, -120)]:
        pt = _pt(yaw, pitch, roll)
        g_body = view_matrix(yaw, pitch, roll).T @ np.array([0.0, 1.0, 0.0])
        src = _gravity_sphere(tmp_path, g_body)
        ib = _render(tmp_path, src, pt, "b.mp4")
        ish = _render(tmp_path, src, pt, "s.mp4", shift=True)
        tb, rb = _gravity_horizon(ib)
        ts, rs = _gravity_horizon(ish)
        assert abs(tb) <= 0.5, (yaw, pitch, roll, tb)
        assert abs(ts - tb) <= 0.5, (yaw, pitch, roll, tb, ts)
        # composition row pin: <=2 px at the synthetic triples; at
        # the large pitch+roll slot and at |roll| > 90 the shifted
        # horizon edge is soft
        # (multi-row equirect resampling) and its measured row
        # carries ~4 px of asymmetric-blur bias, so 6 px there --
        # the analytic row is exact (dy = fy*tan(theta) pinned in
        # test_axis_offset_matches_independent_projection).
        row_tol = 6.0 if roll == -72.4 or abs(roll) > 90.0 else 2.0
        assert abs(rs - rb) <= row_tol, (yaw, pitch, roll, rb, rs)


def test_multipoint_crop_sendcmd_through_ffmpeg(tmp_path):
    """Two-point path: per-frame crop x/y sendcmd tracks the changing
    slot, so the axis dot stays centred on the last frame (roll 35),
    not just on a single-point render."""
    yaw, pitch = 0.0, -30.0
    src = _sphere(tmp_path, [(yaw, pitch)])
    pts = [_pt(yaw, pitch, 0.0, t=0.0), _pt(yaw, pitch, 35.0, t=0.9)]
    out = Path(tmp_path) / "m.mp4"
    render(src, out, pts, size=SIZE, input_projection="equirect",
           input_fov=360.0, dual_stream=False, start=0.0, duration=1.0,
           preset="ultrafast", shift_lens=True)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out), "-vf", "format=gray",
         "-f", "rawvideo", "-"],
        capture_output=True, check=True).stdout
    npx = SIZE[0] * SIZE[1]
    last = np.frombuffer(raw[9 * npx:10 * npx], np.uint8).astype(
        float).reshape(SIZE[1], SIZE[0])
    c = _find_dot(last, (SIZE[0] / 2, SIZE[1] / 2))
    assert c is not None
    assert abs(c[0] - SIZE[0] / 2) <= 5.0, c
    assert abs(c[1] - SIZE[1] / 2) <= 5.0, c


def test_subject_identity_through_ffmpeg(tmp_path):
    """Axis blob at centre in both renders (<= 2 px) at pitch-15 triples."""
    for yaw, pitch, roll in [(7, -15, 0), (-6.66, -15, 19.34)]:
        pt = _pt(yaw, pitch, roll)
        src = _sphere(tmp_path, [(yaw, pitch)])
        cb = _find_dot(_render(tmp_path, src, pt, "b.mp4"), _predict(pt, yaw, pitch, False))
        cs = _find_dot(_render(tmp_path, src, pt, "s.mp4", shift=True),
                       _predict(pt, yaw, pitch, True))
        assert cb is not None and cs is not None
        assert abs(cs[0] - cb[0]) <= 2.0 and abs(cs[1] - cb[1]) <= 2.0, (
            yaw, pitch, roll, cb, cs)


def test_extreme_triples_through_ffmpeg(tmp_path):
    """Extreme banked triples incl. seam render and centre.

    Tolerance grows with |pitch|: a planted equirect dot 60 deg
    off the (level) principal point resamples asymmetrically and
    its thresholded centroid skews ~9 px radially -- a measurement
    artefact of the planted dot, not an axis offset (the analytic
    centre pin is exact in test_axis_offset_matches_independent_
    projection).
    """
    for yaw, pitch, roll, tol in [(170, -45, 30, 5.0), (-160, -45, -25, 5.0),
                                  (0, -25, 40, 5.0), (-160, -60, -25, 12.0)]:
        pt = _pt(yaw, pitch, roll)
        src = _sphere(tmp_path, [(yaw, pitch)], dot_r2=4)
        cb = _find_dot(_render(tmp_path, src, pt, "b.mp4"), _predict(pt, yaw, pitch, False))
        cs = _find_dot(_render(tmp_path, src, pt, "s.mp4", shift=True),
                       _predict(pt, yaw, pitch, True))
        assert cb is not None and cs is not None, (yaw, pitch, roll)
        assert abs(cs[0] - cb[0]) <= tol and abs(cs[1] - cb[1]) <= tol, (
            yaw, pitch, roll, cb, cs)


def test_legacy_default_unchanged_and_cli_gate(tmp_path):
    """default render() graph carries no crop stage; CLI gate is
    off by default for subject-track serving (explicit opt-in
    only, no-shift env veto)."""
    src = _sphere(tmp_path, [])
    pt = _pt(-51, -38, 18)
    plain = " ".join(render(src, tmp_path / "p.mp4", [pt], size=SIZE,
                             input_projection="equirect", input_fov=360.0,
                             dual_stream=False, start=0.0, duration=0.2,
                             preset="ultrafast", dry_run=True))
    assert "crop@view" not in plain
    assert f":w={SIZE[0]}:h={SIZE[1]}" in plain
    shifted = " ".join(render(src, tmp_path / "s.mp4", [pt], size=SIZE,
                               input_projection="equirect", input_fov=360.0,
                               dual_stream=False, start=0.0, duration=0.2,
                               preset="ultrafast", dry_run=True,
                               shift_lens=True))
    plan = plan_shift_lens([pt], SIZE)
    assert "crop@view" in shifted
    assert f":w={plan.canvas_size[0]}:h={plan.canvas_size[1]}" in shifted

    cov = (0.0, 10.0)
    # off by default for subject-track serving; the explicit
    # STEADYCUT_SHIFT_LENS opt-in enables it, and the no-shift
    # env vetoes even an opt-in
    assert shift_lens_enabled(True, cov, "") is False
    assert shift_lens_enabled(True, cov, "", "0") is False
    assert shift_lens_enabled(True, cov, "", "1") is True
    assert shift_lens_enabled(True, cov, "0", "1") is True
    assert shift_lens_enabled(True, cov, "1", "1") is False
    assert shift_lens_enabled(True, cov, "1") is False
    assert shift_lens_enabled(False, cov, "", "1") is False
    assert shift_lens_enabled(True, None, "", "1") is False


# Production slot triples captured from a ski subject-track serving
# window (fov 120 on 960x720) at clip-relative 6/8/10/13 s; yaw is
# wrapped to [-180, 180). Their levelling angles are ~46/70/73/58 deg,
# so the 20-degree cap binds at every triple.
_PRODUCTION_TRIPLES = [
    (6.0, 172.02987783807995, -43.7392381981886, -22.905043667721706),
    (8.0, -155.6300246912543, -38.07367605074756, -73.00674840727935),
    (10.0, -151.23900694727683, -41.60386376179216, -74.25846278453047),
    (13.0, -174.29830563066028, -47.635244129890815, -46.360605184030376),
]


def test_delivered_size_at_production_triples_through_ffmpeg(tmp_path):
    """Delivered axis-dot size, shift-on (capped) vs off, in [0.8, 1.25].

    The centre-only pins above cannot see the off-centre-crop
    stretch: the axis always lands at the crop centre, but its
    delivered scale grows by sec/sec^2 of the angle between the
    shifted canvas axis and the slot axis. At these triples the
    uncapped stretch is up to ~5x; the 20-degree cap bounds the
    bbox ratios at the subject. Serving itself does not request
    the shift (see the CLI gate pin); this exercises the explicit
    shift path the cap protects.
    """
    for rel, yaw, pitch, roll in _PRODUCTION_TRIPLES:
        pt = _pt(yaw, pitch, roll)
        # premise: the cap binds at every triple (theta > 20 deg)
        assert abs(_level_angle_deg(pt)) > 20.0, (rel, _level_angle_deg(pt))
        src = _sphere(tmp_path, [(yaw, pitch)])
        wb, hb = _dot_bbox(_render(tmp_path, src, pt, "b.mp4"))
        ws, hs = _dot_bbox(_render(tmp_path, src, pt, "s.mp4", shift=True))
        rw, rh = ws / wb, hs / hb
        assert 0.8 <= rw <= 1.25, (rel, (wb, hb), (ws, hs), rw)
        assert 0.8 <= rh <= 1.25, (rel, (wb, hb), (ws, hs), rh)
        plan = plan_shift_lens([pt], SIZE)
        assert abs(plan.alphas[0] * _level_angle_deg(pt)) <= 20.0 + 1e-6, rel
