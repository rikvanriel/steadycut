"""Shift-lens framing: level axis + crop shift (subject-track serving).

Synthetic pins through real ffmpeg, plus plan geometry. The slot
transform retains Euler yaw/roll exactly and blends pitch toward 0
(the measured invariance: horizon tilt is a function of
roll only, so a pitch-only change at retained roll cannot tilt the
horizon -- re-solving roll to retain some other vector rotates the
frame, as the re-solved variant showed).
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
    build_command_file,
    build_crop_command_file,
    plan_shift_lens,
    render,
    shift_lens_feet_alpha,
    shift_lens_offsets,
)
from steadycut.steadycut import shift_lens_enabled

SIZE = (960, 720)
FOV = 120.0
FX = (SIZE[0] / 2.0) / math.tan(math.radians(FOV) / 2.0)
FY = (SIZE[1] / 2.0) / math.tan(math.radians(FOV * SIZE[1] / SIZE[0]) / 2.0)


def _pt(yaw, pitch, roll, t=0.0):
    return ControlPoint(t=t, yaw=yaw, pitch=pitch, roll=roll, fov=FOV)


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


def _horizon_tilt(img):
    """Horizon slope (deg, pixel space) from median-profile bin crossings."""
    h, w = img.shape
    bx, by = [], []
    for i in range(24):
        prof = np.median(img[:, i * w // 24:(i + 1) * w // 24], axis=1)
        cand = [r for r in range(6, h - 1)
                if prof[r - 1] >= 120 > prof[r] and prof[r - 1] - prof[r] > 20]
        if not cand:
            continue
        r = cand[0]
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
    return math.degrees(math.atan(slope))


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
def test_slot_yaw_roll_retained_exactly():
    """Frame orientation == levelled-slot definition: same yaw/roll, pitch 0."""
    pt = _pt(yaw=-151.0, pitch=-38.0, roll=18.0)
    plan = plan_shift_lens([pt], SIZE)
    q = plan.points[0]
    assert q.yaw == pt.yaw and q.roll == pt.roll and q.t == pt.t
    assert plan.alphas[0] == 1.0
    assert q.pitch == 0.0


def test_axis_offset_matches_independent_projection():
    """Crop origins place the original axis at the output centre."""
    for yaw, pitch, roll in [(7, -15, 0), (-51, -38, 18), (37, -25, -12),
                             (-155.6, -37.6, -72.4)]:  # large pitch+roll slot
        pt = _pt(yaw, pitch, roll)
        plan = plan_shift_lens([pt], SIZE)
        wc, hc = plan.canvas_size
        _, x0, y0 = plan.crop_origins[0]
        dx, dy = shift_lens_offsets(pt, SIZE, 1.0)
        assert x0 == (wc - SIZE[0]) / 2.0 + dx
        assert y0 == (hc - SIZE[1]) / 2.0 + dy
        # independent recomputation from the slot composition
        f = yaw_pitch_to_dir(yaw, pitch)
        c = view_matrix(yaw, 0.0, roll) @ f
        assert dx == pytest.approx(FX * c[0] / c[2], rel=1e-9)
        assert dy == pytest.approx(-FY * c[1] / c[2], rel=1e-9)
        # horizon tilt (projected elevation-0 points) is invariant
        # under the pitch->0 retained-yaw/roll change at every triple,
        # including the large pitch+roll slot above -- the analytic form
        # of the through-ffmpeg horizon pin below.
        def _tilt(p):
            pts = []
            for off in (-40, 40):
                d = yaw_pitch_to_dir(yaw + off, 0.0)
                cc = view_matrix(yaw, p, roll) @ d
                pts.append((FX * cc[0] / cc[2], -FY * cc[1] / cc[2]))
            return math.degrees(math.atan2(pts[1][1] - pts[0][1],
                                           pts[1][0] - pts[0][0]))
        assert abs(_tilt(0.0) - _tilt(pitch)) <= 0.5


def test_zero_roll_y0_is_the_tan_formula():
    """At zero roll, y0 = (Hc-H)/2 - fy*tan(alpha*pitch) exactly."""
    for pitch in (-15.0, -38.0, 20.0):
        pt = _pt(10.0, pitch, 0.0)
        plan = plan_shift_lens([pt], SIZE)
        _, x0, y0 = plan.crop_origins[0]
        wc, hc = plan.canvas_size
        assert y0 == pytest.approx(
            (hc - SIZE[1]) / 2.0 - FY * math.tan(math.radians(pitch)),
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
    """Extreme pitch: alpha reduced so |shift| <= frame dimension."""
    pt = _pt(0.0, -80.0, 5.0)
    plan = plan_shift_lens([pt], SIZE)
    assert plan.alphas[0] < 1.0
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
    """Regression pin: per-frame h_fov must carry the CANVAS fov, or the
    sendcmd refocals the enlarged canvas (x-only displacement)."""
    pt = _pt(-51, -38, 18)
    plan = plan_shift_lens([pt], SIZE)
    q = plan.points[0]
    wc, _hc = plan.canvas_size
    expect = math.degrees(2 * math.atan2(wc, 2 * FX))
    assert q.fov == pytest.approx(expect, rel=1e-9)
    assert q.fov != pt.fov  # canvas enlarged: the carry is load-bearing
    txt = build_command_file(plan.points)
    assert f"h_fov {expect:.4f}" in txt
    assert f"h_fov {pt.fov:.4f}" not in txt
    # crop commands drive BOTH axes at frame cadence
    origins = [(0.0, 10.0, 20.0), (2.0, 30.0, 60.0)]
    ctxt = build_crop_command_file(origins, fps=10.0)
    xs = [l for l in ctxt.splitlines() if " crop@view x " in l]
    ys = [l for l in ctxt.splitlines() if " crop@view y " in l]
    assert len(xs) == len(ys) == 21
    assert xs[0].endswith(" x 10;") and xs[-1].endswith(" x 30;")
    assert ys[0].endswith(" y 20;") and ys[-1].endswith(" y 60;")


def test_coverage_gates_alpha_inside_only():
    pts = [_pt(0, -20, 3, t=0.0), _pt(0, -20, 3, t=1.5), _pt(0, -20, 3, t=3.0)]
    plan = plan_shift_lens(pts, SIZE, coverage=(1.0, 2.0))
    assert plan.alphas == [0.0, 1.0, 0.0]
    assert plan.points[0].pitch == -20.0 and plan.points[1].pitch == 0.0
    wc, hc = plan.canvas_size
    assert plan.crop_origins[0][1] == (wc - SIZE[0]) / 2.0
    assert plan.crop_origins[0][2] == (hc - SIZE[1]) / 2.0


# ------------------------------------------------------------- through ffmpeg
def test_keystone_vanishes_through_ffmpeg(tmp_path):
    """Banked pitched keystone (>3 deg at these triples) -> level (<=0.75 deg)."""
    for yaw, pitch, roll in [(7, -15, 0), (37, -25, -12)]:
        pt = _pt(yaw, pitch, roll)
        dots = [(yaw + s * 30, pitch + e) for s in (-1, 1) for e in (20, -20)]
        src = _sphere(tmp_path, dots)
        ks_banked, _ = _keystone(_render(tmp_path, src, pt, "b.mp4"), pt, False)
        ks_shift, leans = _keystone(
            _render(tmp_path, src, pt, "s.mp4", shift=True), pt, True)
        assert abs(ks_banked) > 3.0, (yaw, pitch, roll, ks_banked)
        assert abs(ks_shift) <= 0.75, (yaw, pitch, roll, ks_shift)
        # retained roll: both sides lean together (common mode), no
        # differential rotation between the frame sides
        assert leans[0] == pytest.approx(leans[1], abs=1.5)


def test_horizon_tilt_retained_through_ffmpeg(tmp_path):
    """Shift-vs-banked horizon tilt <= 0.5 deg at banked triples.

    A large pitch+roll slot is covered only by the analytic pin
    (test_axis_offset_matches_independent_projection): at that roll
    its horizon leaves the frame, so no through-ffmpeg tilt exists.
    A roll re-solve would rotate the horizon by the roll delta; the
    retained-Euler transform cannot (tilt is a function of roll only).
    """
    src = _sphere(tmp_path, [])
    for yaw, pitch, roll in [(7, -15, 0), (-6.66, -15, 19.34),
                             (-51, -25, 18), (37, -25, -12)]:
        pt = _pt(yaw, pitch, roll)
        tb = _horizon_tilt(_render(tmp_path, src, pt, "b.mp4"))
        ts = _horizon_tilt(_render(tmp_path, src, pt, "s.mp4", shift=True))
        assert abs(ts - tb) <= 0.5, (yaw, pitch, roll, tb, ts)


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
    subject-track-only with the env opt-out."""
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
    assert shift_lens_enabled(True, cov, "") is True
    assert shift_lens_enabled(True, cov, "0") is True
    assert shift_lens_enabled(True, cov, "1") is False
    assert shift_lens_enabled(False, cov, "") is False
    assert shift_lens_enabled(True, None, "") is False
