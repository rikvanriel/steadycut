"""Stride subject tracker + track format v1.

The hermetic tests cross layers -- synthetic sphere media ->
sequentially decoded crops -> TrackerNano track -> v1 file ->
absolute-aim consumption -> rendered clip pixels, with the subject
judged near the delivered centre. The occlusion falsifier and the
LRV seam-crossing case are separate synthetic scenes. The T3
crossing falsifier adds a same-appearance two-skier scene: the
segment goes lost at the crossing approach, a manual re-seed on
the correct skier rejoins it with the gap reported lost, and the
joined track renders the re-seeded skier centred. Real footage
is env-gated skip-with-reason (never a CI hard dependency).

Ground truth for the sphere scenes is analytic (own RotY + world
subject path), while tracking goes through subject_coords IMU
integration at the render sync offset, so a wrong axis/sign in the
module cannot cancel against itself.

Gate numbers quoted in the commit history for this file were
measured in the repo venv with opencv-python-headless 5.1.0.95
(cv2 5.1.0); TrackerNano behaviour is OpenCV-version sensitive, so
re-measure before quoting them against another version.
"""
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from steadycut.ingest.telemetry import Telemetry

PAN_DPS = 10.0
SHAKE_DEG = 3.0
SHAKE_HZ = 3.0
OFFSET_MS = 50.0
FPS = 30
DUR = 3.0
NFRAMES = 90
SEED_PITCH = 5.0
PATCH_DEG = 12.0
OCC = (1.2, 2.7)          # occluder window (media s): 1.5 s > 1 s falsifier
CROSS_DUR = 4.0
CROSS_TCROSS = 2.0       # same-appearance crossing instant (media s)
RESEED_T = 3.0           # manual re-seed time in the crossing stack scene
REPO = Path(__file__).resolve().parents[3]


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


def _subject_aimed(pts, track_path, imu, axis_map, offset_ms, start=0.0):
    """Subject track v1 -> slots through build_aim/compose.

    Accepted samples become world anchors via
    `track_to_aim_anchors` (lost samples carry none, so the aim
    lerps across a lost span); composition, gravity levelling and
    coverage are exactly `_aimed`. Returns (out, n, coverage,
    covered, lost_spans) on the pts clock.
    """
    from steadycut.framing.subject_tracker import (
        load_track, lost_spans, track_to_aim_anchors)
    samples = load_track(track_path)
    spans = [(a - start, b - start) for a, b in lost_spans(samples)]
    anchors = track_to_aim_anchors(samples, start=start)
    out, n, cov, covered = _aimed(
        pts, anchors, imu, axis_map, offset_ms, start=start)
    return out, n, cov, covered, spans


def _theta(t):
    rel = (t - OFFSET_MS / 1000.0) + 0.5
    return PAN_DPS * rel + SHAKE_DEG * np.sin(2 * np.pi * SHAKE_HZ * rel)


def _rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _subject_world_yaw(t):
    return 20.0 + 3.0 * t


def _gt_body_dir(t):
    from steadycut.framing.subject_coords import yaw_pitch_to_dir
    return _rot_y(-_theta(t)) @ yaw_pitch_to_dir(_subject_world_yaw(t),
                                                 SEED_PITCH)


def _telemetry(dur=DUR):
    hz = 1000.0
    t = -0.5 + np.arange(int((dur + 1.0) * hz)) / hz
    gyro = np.zeros((len(t), 3))
    # Raw yaw column: sign applied (AXIS yaw=(1,-1)); body_attitudes
    # applies the sign back, so the integrated attitude is the analytic
    # pan+shake _theta the scene is generated from.
    from steadycut.testing.synthetic_profile import AXIS
    gyro[:, 1] = AXIS.yaw[1] * (
        PAN_DPS + SHAKE_DEG * 2 * np.pi * SHAKE_HZ * np.cos(
            2 * np.pi * SHAKE_HZ * (t + 0.5)))
    accel = np.column_stack([np.zeros(len(t)),
                             np.full(len(t), 9.81), np.zeros(len(t))])
    return Telemetry(time_s=t, gyro=gyro, accel=accel, model="synthetic")


def _texture():
    rng = np.random.default_rng(7)
    small = rng.integers(40, 256, (14, 14)).astype(np.uint8)
    tex = cv2.resize(small, (68, 68), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(tex, (3, 3), 0)


def _sphere_frame(t, tex, occluded=False):
    cols, rows = 2048, 1024
    img = np.zeros((rows, cols), np.uint8)
    d = _gt_body_dir(t)
    lon = np.degrees(np.arctan2(d[0], d[2]))
    lat = np.degrees(np.arcsin(d[1]))
    pw = int(PATCH_DEG / 360.0 * cols)
    ph = int(PATCH_DEG / 180.0 * rows)
    cx = int((lon + 180.0) / 360.0 * cols) % cols
    cy = int((90.0 - lat) / 180.0 * rows)
    if occluded:
        ow, oh = pw * 3, ph * 3
        yy, xx = np.mgrid[0:oh, 0:ow]
        occ = (((xx // 8) % 2) * 80 + 40).astype(np.uint8)
        patch = cv2.GaussianBlur(occ, (3, 3), 0)
    else:
        patch = cv2.resize(tex, (pw, ph))
    y0, y1 = cy - patch.shape[0] // 2, cy - patch.shape[0] // 2 + patch.shape[0]
    x0, x1 = cx - patch.shape[1] // 2, cx - patch.shape[1] // 2 + patch.shape[1]
    img[y0:y1, x0:x1] = patch
    return img


def _write_video(path, frames, cols, rows):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
         "-s", f"{cols}x{rows}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p", str(path)],
        input=np.stack(frames).tobytes(), check=True)


@pytest.fixture(scope="module")
def nano_weights():
    from steadycut import models
    try:
        return models.ensure("nanotrack")
    except Exception as exc:            # offline CI without the cache
        pytest.skip(f"nanotrack weights unavailable: {exc}")


@pytest.fixture(scope="module")
def sphere_scene(tmp_path_factory):
    """(sphere.mp4, telemetry, texture) for the clean + occluded scenes."""
    tmp = tmp_path_factory.mktemp("t2sphere")
    tex = _texture()
    src = tmp / "sphere.mp4"
    _write_video(src, [_sphere_frame(k / FPS, tex)
                       for k in range(NFRAMES + 2)], 2048, 1024)
    occ_src = tmp / "sphere_occ.mp4"
    _write_video(occ_src,
                 [_sphere_frame(k / FPS, tex,
                                occluded=OCC[0] <= k / FPS < OCC[1])
                  for k in range(NFRAMES + 2)], 2048, 1024)
    return src, occ_src, _telemetry(), tex


def _attitudes(imu):
    from steadycut.framing.subject_coords import body_attitudes
    from steadycut.testing.synthetic_profile import AXIS
    return body_attitudes(imu.time_s, imu.gyro, AXIS,
                          sync_offset_ms=OFFSET_MS)


def _gt_errors(samples):
    """Angular error (deg) of accepted samples vs the GT world path."""
    from steadycut.framing.subject_coords import yaw_pitch_to_dir
    errs = []
    for s in samples:
        if s.lost:
            continue
        gt = yaw_pitch_to_dir(_subject_world_yaw(s.t), SEED_PITCH)
        got = yaw_pitch_to_dir(s.yaw_deg, s.pitch_deg)
        errs.append(float(np.degrees(np.arccos(np.clip(gt @ got, -1, 1)))))
    return np.asarray(errs)


def _track_sphere(src, imu):
    from steadycut.framing.subject_tracker import (
        EquirectVideoCrops, TrackSeed, stride_sample_times, track_subject)
    t_s, q_w = _attitudes(imu)
    seed = TrackSeed(t=0.0, world_yaw_deg=_subject_world_yaw(0.0),
                     world_pitch_deg=SEED_PITCH, size_deg=PATCH_DEG)
    with EquirectVideoCrops(src) as provider:
        times = stride_sample_times(0.0, DUR, FPS, hz=10.0)
        return track_subject(provider, seed, t_s, q_w, times)


# ------------------------------------------------------------------ units
def test_track_format_roundtrip_and_validation(tmp_path):
    from steadycut.framing.subject_tracker import (
        TrackSample, load_track, write_track)
    samples = [TrackSample(0.0, 10.0, 5.0, 1.0, False),
               TrackSample(0.1, 10.4, 5.1, 0.0, True),
               TrackSample(0.2, 10.8, 5.2, 0.5, False, bridged=True),
               TrackSample(0.3, 11.2, 5.3, 0.25, False, coasted=True)]
    p = write_track(tmp_path / "t.json", samples)
    assert load_track(p) == samples
    # Bridged-era 6-key rows (pre-coasted files) load with
    # coasted=False; legacy 5-key rows (pre-bridged files) likewise
    # load with bridged=False.
    prev = tmp_path / "prev.json"
    prev.write_text(json.dumps(
        [{k: v for k, v in x.to_dict().items() if k != "coasted"}
         for x in samples[:3]]))
    assert load_track(prev) == samples[:3]
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(
        [{k: v for k, v in x.to_dict().items()
          if k not in ("bridged", "coasted")}
         for x in samples[:2]]))
    assert load_track(legacy) == samples[:2]
    for mutate in (
            lambda d: d[0].pop("conf"),
            lambda d: d[0].update(extra=1),
            lambda d: d[0].update(conf=1.5),
            lambda d: d[0].update(lost=0),
            lambda d: d[0].update(bridged=0),
            lambda d: d[0].update(coasted=0),
            lambda d: d[2].update(lost=True),
            lambda d: d[3].update(lost=True),
            lambda d: d[3].update(bridged=True),
            lambda d: d[1].update(t=0.0),
            lambda d: d[0].update(yaw="x")):
        m = json.loads(p.read_text())
        mutate(m)
        badp = tmp_path / "bad.json"
        badp.write_text(json.dumps(m))
        with pytest.raises(ValueError):
            load_track(badp)
    with pytest.raises(ValueError):
        TrackSample(0.0, 0.0, 0.0, 0.5, True, bridged=True)
    with pytest.raises(ValueError):
        TrackSample(0.0, 0.0, 0.0, 0.25, True, coasted=True)
    with pytest.raises(ValueError):
        TrackSample(0.0, 0.0, 0.0, 0.5, False, bridged=True, coasted=True)


def test_track_to_aim_drops_lost_unwraps_and_spans():
    from steadycut.framing.subject_tracker import (
        TrackSample, lost_spans, track_to_aim_anchors)
    s = [TrackSample(0.0, 170.0, 0.0, 1.0, False),
         TrackSample(0.1, 175.0, 0.0, 0.0, True),
         TrackSample(0.2, -175.0, 2.0, 0.9, False),
         TrackSample(0.3, -170.0, 2.0, 0.0, True),
         TrackSample(0.4, -165.0, 2.0, 0.0, True)]
    anchors = track_to_aim_anchors(s)
    # Clip-relative shift: media-time samples minus the clip start.
    shifted = track_to_aim_anchors(
        [TrackSample(t=10.0, yaw_deg=5.0, pitch_deg=1.0, conf=0.9,
                     lost=False)], start=10.0)
    assert shifted == [(0.0, 5.0, 1.0)]
    assert anchors == [(0.0, 170.0, 0.0), (0.2, 185.0, 2.0)]
    assert lost_spans(s) == [(0.1, 0.1), (0.3, 0.4)]
    assert track_to_aim_anchors(s[1:2]) == []


def test_seed_box_geometry():
    from steadycut.framing.subject_tracker import seed_box_in_crop
    x, y, w, h = seed_box_in_crop(12.0, (256, 256), 60.0)
    fpx = 128.0 / np.tan(np.radians(30.0))
    assert w == pytest.approx(2 * fpx * np.tan(np.radians(6.0)), abs=1)
    assert (x, y) == ((256 - w) // 2, (256 - h) // 2)
    assert seed_box_in_crop(170.0, (256, 256), 60.0)[2] == 252   # clamped


def test_cli_flag_and_envelope_key_together():
    from steadycut.job import ENVELOPE_KEYS
    from steadycut.steadycut import build_parser
    ns = build_parser().parse_args(["x.insv"])
    assert ns.subject_track is None
    assert "subject_track" in ENVELOPE_KEYS
    ns2 = build_parser().parse_args(["x.insv", "--subject-track", "t.json"])
    assert ns2.subject_track == "t.json"


def test_subject_track_aim_identity_and_all_lost(tmp_path):
    """V1 -> aim on identity attitudes: accepted anchors land exact,
    lost samples carry no anchor (the aim lerps across the gap), and
    an all-lost track passes through with spans still reported."""
    from steadycut.framing.subject_tracker import TrackSample, write_track
    from steadycut.render.reframe import ControlPoint
    from steadycut.testing.synthetic_profile import AXIS
    # Zero gyro + constant up accel: WORLD == BODY at every sample, so
    # the composed slots read the anchors back exactly.
    tt = np.arange(5000) / 1000.0
    imu = Telemetry(time_s=tt, gyro=np.zeros((len(tt), 3)),
                    accel=np.column_stack([np.zeros(len(tt)),
                                           np.full(len(tt), 9.81),
                                           np.zeros(len(tt))]),
                    model="synthetic")
    pts = [ControlPoint(t=float(t), yaw=999.0, pitch=35.0, roll=3.0)
           for t in range(5)]
    track = tmp_path / "subj.json"
    write_track(track, [TrackSample(1.0, 170.0, 10.0, 1.0, False),
                        TrackSample(2.0, 180.0, 15.0, 0.0, True),
                        TrackSample(3.0, -170.0, 20.0, 0.9, False)])
    out, n, cov, covered, spans = _subject_aimed(
        pts, track, imu, AXIS, 0.0)
    assert n == 2 and cov == (1.0, 3.0) and covered == [1, 2, 3]
    assert spans == [(2.0, 2.0)]
    # compose() rebuilds every point; outside coverage the values
    # pass through unchanged.
    for o, q in ((out[0], pts[0]), (out[4], pts[4])):
        assert (o.yaw, o.pitch, o.roll) == (q.yaw, q.pitch, q.roll)
    # Seam: t=2 is the lost sample; the aim lerps 170 -> 190 (the
    # unwrapped -170) across it, halfway at exactly 180.
    assert out[1].yaw == pytest.approx(170.0) and out[1].pitch == pytest.approx(10.0)
    assert out[2].yaw == pytest.approx(180.0) and out[2].pitch == pytest.approx(15.0)
    assert out[3].yaw == pytest.approx(190.0) and out[3].pitch == pytest.approx(20.0)
    write_track(track, [TrackSample(1.0, 0.0, 0.0, 0.0, True)])
    out2, n2, cov2, covered2, spans2 = _subject_aimed(
        pts, track, imu, AXIS, 0.0)
    assert (n2, cov2, covered2) == (0, None, [])
    assert spans2 == [(1.0, 1.0)]
    assert all(o.yaw == p.yaw for o, p in zip(out2, pts))


def test_step_gate_is_live_at_crop_corner():
    """The centre-step bound is a live corner-sanity gate: a box
    centre near the crop corner (max offset 39.23 deg for a 60 deg
    crop) beyond the 35 deg default is lost, while a centre well
    inside the bound is accepted. Flat patches keep the appearance
    bound out of this test (constant patch NCC is 0 by convention).
    """
    from steadycut.framing.subject_tracker import (
        TrackSeed, track_subject)
    t_s = np.arange(0, 200) / 100.0
    q_w = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(t_s), 1))

    class _FlatProvider:
        def crop(self, t, yaw_body, pitch_body, crop_hw=(256, 256), fov=60.0):
            return np.full((256, 256, 3), 128, np.uint8)

    seed = TrackSeed(t=0.0, world_yaw_deg=10.0, world_pitch_deg=0.0,
                     size_deg=6.0)
    corner = track_subject(
        _FlatProvider(), seed, t_s, q_w, [0.0, 0.1],
        tracker_factory=lambda: _FakeTracker([(0, 0, 20, 20)]))
    assert corner.samples[1].lost
    assert corner.samples[1].yaw_deg == 10.0       # hold-last seed
    inside = track_subject(
        _FlatProvider(), seed, t_s, q_w, [0.0, 0.1],
        tracker_factory=lambda: _FakeTracker([(40, 40, 20, 20)]))
    assert not inside.samples[1].lost


class _FakeTracker:
    """Deterministic tracker: returns scripted boxes, score 0.9."""

    def __init__(self, boxes):
        self._boxes = list(boxes)
        self.init_box = None

    def init(self, crop, box):
        self.init_box = box

    def update(self, crop):
        return True, self._boxes.pop(0)

    def getTrackingScore(self):
        return 0.9


class _RecordingProvider:
    """Smooth-gradient crops (every patch correlates); records centres."""

    def __init__(self):
        yy, xx = np.mgrid[0:256, 0:256]
        wave = 128 + 50 * np.sin(xx / 31.0) + 50 * np.cos(yy / 27.0)
        self.img = cv2.cvtColor(wave.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        self.centres = []

    def crop(self, t, yaw_body, pitch_body, crop_hw=(256, 256), fov=60.0):
        self.centres.append((t, yaw_body, pitch_body))
        return self.img.copy()


def test_crop_frame_invariant_box_uses_saved_centre():
    """Crop-frame invariant in product code: the box from sample N converts
    against the crop centre rendered for sample N, saved before the
    update -- not against the updated prediction."""
    from steadycut.framing.subject_coords import rectilinear_pixel_ray
    from steadycut.framing.subject_tracker import (
        TrackSeed, seed_box_in_crop, track_subject)
    t_s = np.arange(0, 200) / 100.0
    q_w = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(t_s), 1))
    provider = _RecordingProvider()
    bw = seed_box_in_crop(6.0, (256, 256), 60.0)[2]
    off_box = (128 - bw // 2 + 25, 128 - bw // 2, bw, bw)   # centre +25px (~6.4 deg, inside the step gate)
    centre_box = (128 - bw // 2, 128 - bw // 2, bw, bw)
    fake = _FakeTracker([off_box, centre_box])
    seed = TrackSeed(t=0.0, world_yaw_deg=0.0, world_pitch_deg=0.0,
                     size_deg=6.0)
    res = track_subject(provider, seed, t_s, q_w, [0.0, 0.1, 0.2],
                        tracker_factory=lambda: fake)
    s1 = res.samples[1]
    # Expected: box centre rayed in the crop centred at BODY (0, 0).
    ray = rectilinear_pixel_ray(off_box[0] + off_box[2] / 2, off_box[1] + off_box[3] / 2,
                                256, 256, 60.0, 0.0, 0.0)
    expected_yaw = float(np.degrees(np.arctan2(ray[0], ray[2])))
    assert s1.yaw_deg == pytest.approx(expected_yaw, abs=1e-9)
    assert not s1.lost
    # The wrong-frame conversion (against the new prediction == the
    # measured direction itself) would read ~0 offset from s1; the
    # recorded crop centres show sample 2 centred on s1, which is
    # where centre_box then lands.
    assert provider.centres[1][1:] == pytest.approx((0.0, 0.0), abs=1e-9)
    # sample 2's centre is the last accepted direction s1 (identity
    # attitudes: BODY == WORLD, no velocity term by design)
    assert provider.centres[2][1] == pytest.approx(s1.yaw_deg, abs=1e-9)


def test_lost_stays_lost_and_holds_last():
    from steadycut.framing.subject_tracker import (
        TrackSeed, track_subject)
    t_s = np.arange(0, 200) / 100.0
    q_w = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(t_s), 1))

    class FailAtSecond(_FakeTracker):
        def __init__(self):
            super().__init__([])
            self.calls = 0

        def update(self, crop):
            self.calls += 1
            if self.calls == 2:
                return False, (0, 0, 10, 10)
            return True, (128 - 23, 128 - 23, 46, 46)

    seed = TrackSeed(t=0.0, world_yaw_deg=10.0, world_pitch_deg=0.0,
                     size_deg=6.0)
    res = track_subject(_RecordingProvider(), seed, t_s, q_w,
                        [0.0, 0.1, 0.2, 0.3],
                        tracker_factory=FailAtSecond)
    s = res.samples
    assert not s[1].lost and s[2].lost and s[3].lost
    assert s[2].yaw_deg == s[1].yaw_deg and s[3].yaw_deg == s[1].yaw_deg
    assert res.stats.n_lost == 2
    from steadycut.framing.subject_tracker import track_to_aim_anchors
    assert [a[0] for a in track_to_aim_anchors(s)] == [0.0, 0.1]


# ------------------------------------------------------------- stack: clean
def _base_pts(sphere_scene):
    from steadycut.core.pipeline import build_gyro_path
    from steadycut.ingest import telemetry as tele_mod
    from steadycut.testing.synthetic_profile import make_spec
    src, _occ, imu, _tex = sphere_scene
    orig = tele_mod.read_telemetry
    tele_mod.read_telemetry = lambda path, profile=None: imu
    try:
        base = build_gyro_path(make_spec(src, DUR),
                               stamp_offset_ms=OFFSET_MS)
    finally:
        tele_mod.read_telemetry = orig
    return base


def _rendered(tmp, src, pts, name):
    from steadycut.render.reframe import render
    out = tmp / name
    render(src, out, pts, size=(960, 720), input_projection="equirect",
           input_fov=360.0, dual_stream=False, start=0.0,
           duration=DUR, preset="ultrafast")
    return out


def _judge_centre(rendered_path, tex):
    """Angular offset of the subject patch from the output centre.

    Judges every 5th frame. The match bar (0.45) sits below the
    rendered template correlation measured on this scene (~0.49-0.51
    in every judged frame, aimed and no-aim alike -- the render
    itself caps the correlation), so the bar cannot coin-flip frames
    in or out; the error bounds asserted on the matched frames are
    unchanged. Frame count (>= 10 matched) is asserted by callers.
    """
    from steadycut.testing import synthetic_scene as scn
    tmpl = cv2.resize(tex, (58, 58))
    errs = []
    for k in range(5, NFRAMES, 5):
        frame = scn.read_frame(rendered_path, k)
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
        _minv, maxv, _minl, maxl = cv2.minMaxLoc(res)
        if maxv < 0.45:
            continue
        px = maxl[0] + 29.0
        py = maxl[1] + 29.0
        ray = np.array([(px - 480.0) / (480.0 / np.tan(np.radians(60.0))),
                        -(py - 360.0) / (360.0 / np.tan(np.radians(45.0))),
                        1.0])
        ray /= np.linalg.norm(ray)
        errs.append(float(np.degrees(np.arccos(np.clip(ray[2], -1, 1)))))
    return np.asarray(errs)


@pytest.fixture(scope="module")
def clean_stack(sphere_scene, nano_weights, tmp_path_factory):
    src, _occ, imu, tex = sphere_scene
    tmp = tmp_path_factory.mktemp("t2stack")
    res = _track_sphere(src, imu)
    from steadycut.framing.subject_tracker import write_track
    from steadycut.testing.synthetic_profile import AXIS
    track_path = write_track(tmp / "track.json", res.samples)
    base = _base_pts(sphere_scene)
    pts_aimed, n, cov, _covered, spans = _subject_aimed(
        base, track_path, imu, AXIS, OFFSET_MS)
    assert n > 20 and spans == []
    rendered = _rendered(tmp, src, pts_aimed, "aimed.mp4")
    rendered_noaim = _rendered(tmp, src, base, "noaim.mp4")
    return res, rendered, rendered_noaim, tex


def test_stack_tracker_recovers_world_path(clean_stack):
    res, _r, _rn, _tex = clean_stack
    errs = _gt_errors(res.samples)
    print(f"\nstack track: median err {np.median(errs):.3f} deg "
          f"max {errs.max():.3f} n={len(errs)}; "
          f"ms/sample med {res.stats.sample_ms_median:.1f} "
          f"p90 {res.stats.sample_ms_p90:.1f}; wall "
          f"{res.stats.wall_s:.2f}s / span {res.stats.span_s:.2f}s "
          f"= {res.stats.wall_ratio:.3f}x "
          f"(span-only {res.stats.span_wall_ratio:.3f}x, seed "
          f"{res.stats.seed_ms:.0f} ms incl prefix "
          f"{res.stats.prefix_s:.2f}s media / "
          f"{res.stats.seed_prefix_ms:.0f} ms)")
    assert res.stats.n_lost == 0
    assert np.median(errs) < 2.0 and errs.max() < 5.0


def test_stack_subject_lands_near_aim_in_rendered_pixels(clean_stack):
    _res, rendered, rendered_noaim, tex = clean_stack
    centre = _judge_centre(rendered, tex)
    print(f"\nrendered centre errs deg: {np.round(centre, 3)}")
    assert len(centre) >= 10
    assert np.median(centre) < 1.0 and centre.max() < 2.0
    # Aim-visible falsifier: the same render without the subject
    # track must miss the centre by a wide margin.
    noaim = _judge_centre(rendered_noaim, tex)
    print(f"no-aim centre errs deg: {np.round(noaim, 3)}")
    assert len(noaim) >= 10 and np.median(noaim) > 2.0


def _judge_fractions(rendered_path, tex):
    """Delivered-frame (u, v) of the subject patch per judged frame."""
    from steadycut.testing import synthetic_scene as scn
    tmpl = cv2.resize(tex, (58, 58))
    us, vs = [], []
    for k in range(5, NFRAMES, 5):
        frame = scn.read_frame(rendered_path, k)
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
        _minv, maxv, _minl, maxl = cv2.minMaxLoc(res)
        if maxv < 0.45:
            continue
        us.append((maxl[0] + 29.0) / 960.0)
        vs.append((maxl[1] + 29.0) / 720.0)
    return np.asarray(us), np.asarray(vs)


def test_stack_wander_occupancy_on_rendered_pixels(sphere_scene, nano_weights,
                                                   tmp_path):
    """T4 stack: T3 track -> wander segments -> rendered pixels.

    The subject's WORLD yaw walks 9 degrees over the scene while the
    aim holds inside the flat band, so the delivered subject must
    ROAM (u drifts off centre) yet stay in the middle half with no
    hard violation on the delivered pixels themselves.  The centred
    absolute-aim render of the same track is the control: it keeps
    u at 0.5, which wander mode must measurably differ from.
    """
    src, _occ, imu, tex = sphere_scene
    res = _track_sphere(src, imu)
    base = _base_pts(sphere_scene)
    from steadycut.framing.path_optimizer import (
        occupancy_against_implied, solve_wander_from_samples)
    from steadycut.testing.synthetic_profile import AXIS
    wres = solve_wander_from_samples(
        res.samples, h_fov_deg=float(base[0].fov), aspect_w_h=960.0 / 720.0)
    tracked_yaw = [s.yaw_deg for s in res.samples if not s.lost]
    print(f"\nwander stack: base fov {base[0].fov:.1f}; tracked yaw "
          f"range {np.ptp(tracked_yaw):.2f} deg, wander aim yaw range "
          f"{np.ptp(wres.aim_yaw_deg):.2f} deg; controller wall "
          f"{wres.wall_s:.3f}s")
    assert np.ptp(tracked_yaw) > 5.0
    assert np.ptp(wres.aim_yaw_deg) < 2.0          # held, not chasing
    assert wres.report["hard_frame_violations"] == 0
    # ONE declared basis (arch-7): end-to-end wall including the
    # seed/tracker-init (`stats.wall_s` starts before the seed crop,
    # whose decode covers any media prefix) plus the controller,
    # over the tracked span.  The span-only figure (seed excluded)
    # is not the gate basis.
    cum = (res.stats.wall_s + wres.wall_s) / res.stats.span_s
    print(f"cumulative wall (arch-7 end-to-end incl seed + controller): "
          f"{cum:.3f}x of span {res.stats.span_s:.2f}s")
    assert cum <= 0.5
    pts = list(base)
    for seg in wres.segments():
        pts, n_seg, _cov, _covered = _aimed(
            pts, seg, imu, AXIS, OFFSET_MS)
        assert n_seg == len(seg)
    rendered = _rendered(tmp_path, src, pts, "wander.mp4")
    u, v = _judge_fractions(rendered, tex)
    print(f"rendered wander u: {np.round(u, 3)}")
    assert len(u) >= 10
    occ = occupancy_against_implied(u)
    assert occ["middle_half_fraction"] >= 0.8, occ
    assert np.all((u >= 0.05) & (u <= 0.95))
    assert np.all((v >= 0.05) & (v <= 0.95))
    assert np.max(np.abs(u - 0.5)) > 0.03          # it roamed, not centred
    # Control: centred absolute aim on the same track holds u at 0.5.
    from steadycut.framing.subject_tracker import write_track
    track_path = write_track(tmp_path / "track.json", res.samples)
    pts_c, _n, _cov, _covd, _spans = _subject_aimed(
        base, track_path, imu, AXIS, OFFSET_MS)
    rendered_c = _rendered(tmp_path, src, pts_c, "centred.mp4")
    uc, _vc = _judge_fractions(rendered_c, tex)
    print(f"rendered centred u: {np.round(uc, 3)}")
    assert len(uc) >= 10
    assert np.median(np.abs(uc - 0.5)) < 0.02
    assert np.median(np.abs(u[-len(uc) // 2:] - 0.5)) > np.median(
        np.abs(uc - 0.5)) + 0.02


def _judge_fractions_timed(rendered_path, tex):
    """Delivered-frame (t, u, v) of the subject patch, timed.

    Centroid of the bright patch, not template matching: the
    synthetic sphere background is black, and at the band edge the
    rectilinear render stretches the patch ~2x, which drops a
    fixed-size template match to chance (~0.25) while the patch is
    plainly there.  `tex` is unused and kept for symmetry with
    `_judge_fractions` call sites."""
    from steadycut.testing import synthetic_scene as scn
    ts, us, vs = [], [], []
    for k in range(5, NFRAMES, 5):
        frame = scn.read_frame(rendered_path, k)
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ys, xs = np.where(gray > 60)
        if len(xs) < 100:
            continue
        ts.append(k / FPS)
        us.append(float(xs.mean()) / 960.0)
        vs.append(float(ys.mean()) / 720.0)
    return np.asarray(ts), np.asarray(us), np.asarray(vs)


def test_stack_wander_correcting_aim_on_rendered_pixels(sphere_scene,
                                                         nano_weights,
                                                         tmp_path, monkeypatch):
    """Stack with a CORRECTING wander aim on pixels: the subject's
    world yaw walks fast enough (18 deg/s, 54 degrees over the
    scene) to leave the flat band at the delivered fov, so the
    wander aim must MOVE through the aim composition -- the
    held-aim stack test above never exercises the correcting path,
    so a sign error there would pass it while breaking real
    corrections.  Rendered u must track the aim's predicted u."""
    import sys
    monkeypatch.setattr(sys.modules[__name__], "_subject_world_yaw",
                        lambda t: 20.0 + 18.0 * t)
    _src0, _occ, imu, tex = sphere_scene
    src = tmp_path / "sphere_fast.mp4"
    _write_video(src, [_sphere_frame(k / FPS, tex)
                       for k in range(NFRAMES + 2)], 2048, 1024)
    scene = (src, src, imu, tex)
    res = _track_sphere(src, imu)
    errs = _gt_errors(res.samples)
    assert res.stats.n_lost == 0
    assert np.median(errs) < 2.0 and errs.max() < 5.0
    base = _base_pts(scene)
    from steadycut.framing.path_optimizer import solve_wander_from_samples
    from steadycut.testing.synthetic_profile import AXIS
    wres = solve_wander_from_samples(
        res.samples, h_fov_deg=float(base[0].fov), aspect_w_h=960.0 / 720.0)
    tracked_yaw = [s.yaw_deg for s in res.samples if not s.lost]
    print(f"\ncorrecting stack: tracked yaw range "
          f"{np.ptp(tracked_yaw):.2f} deg, wander aim yaw range "
          f"{np.ptp(wres.aim_yaw_deg):.2f} deg")
    assert np.ptp(tracked_yaw) > 40.0
    # Correcting: the aim moves substantially, but partially
    # (band-edge follow, not slavish centring on the subject).
    assert np.ptp(wres.aim_yaw_deg) > 5.0
    assert np.ptp(wres.aim_yaw_deg) < 0.6 * np.ptp(tracked_yaw)
    assert wres.report["hard_frame_violations"] == 0
    pts = list(base)
    for seg in wres.segments():
        pts, n_seg, _cov, _covered = _aimed(
            pts, seg, imu, AXIS, OFFSET_MS)
        assert n_seg == len(seg)
    rendered = _rendered(tmp_path, src, pts, "wander_correcting.mp4")
    tj, u, v = _judge_fractions_timed(rendered, tex)
    print(f"predicted u range {wres.u_frac.min():.3f}..{wres.u_frac.max():.3f} "
          f"end {wres.u_frac[-1]:.3f}")
    print(f"rendered correcting u: {np.round(u, 3)}")
    assert len(u) >= 10
    assert np.all((u >= 0.05) & (u <= 0.95))
    assert np.all((v >= 0.05) & (v <= 0.95))
    occ_mid = float(np.mean((u >= 0.25) & (u <= 0.75)))
    assert occ_mid >= 0.8, occ_mid
    # Sign/path check on pixels: rendered u follows the wander
    # aim's predicted u (interpolated to the judged frames), and
    # ends right of centre where the subject walked to.
    pred = np.interp(tj, wres.times, wres.u_frac)
    assert np.median(np.abs(u - pred)) < 0.08, (u, pred)
    assert u[-1] > 0.6


# ------------------------------------------------------- falsifier: occlusion
def test_occlusion_reports_lost_no_wander(sphere_scene, nano_weights):
    src, occ_src, imu, _tex = sphere_scene
    res = _track_sphere(occ_src, imu)
    s = res.samples
    errs = _gt_errors([x for x in s if x.t < OCC[0]])
    assert len(errs) and np.median(errs) < 2.0
    first_lost = next(x.t for x in s if x.lost)
    print(f"\nocclusion: first lost at t={first_lost:.2f} "
          f"(occluder from {OCC[0]}), n_lost={res.stats.n_lost}; "
          f"ms/sample med {res.stats.sample_ms_median:.1f}")
    # Lost within one stride of full occlusion, and stays lost for
    # the whole >1 s occlusion (never wandered onto the occluder).
    assert first_lost <= OCC[0] + 0.15
    assert all(x.lost for x in s if OCC[0] + 0.3 <= x.t < OCC[1])
    assert res.stats.n_lost >= 10
    # Hold-last: lost samples keep the last accepted direction
    # exactly, they do not drift toward the occluder centre.
    last_acc = [x for x in s if not x.lost][-1]
    assert all(x.yaw_deg == last_acc.yaw_deg and x.pitch_deg == last_acc.pitch_deg
               for x in s if x.lost)
    # No identity switch after the occlusion: nothing accepted again.
    assert all(x.lost for x in s if x.t > first_lost)


def test_occlusion_gap_beyond_bridge_cap_stays_lost(sphere_scene, nano_weights):
    """Bridging must not resurrect an occlusion wider than the cap:
    a re-seed after the occlusion rejoins the track, but with a cap
    below the bracket interval the occlusion span stays lost (and
    with bridging off entirely it is identical)."""
    from steadycut.framing.subject_tracker import (
        TrackSeed, bridged_spans, lost_spans, stride_sample_times,
        track_subject_with_reseeds, EquirectVideoCrops)
    _src, occ_src, imu, _tex = sphere_scene
    t_s, q_w = _attitudes(imu)
    seeds = [TrackSeed(t=0.0, world_yaw_deg=_subject_world_yaw(0.0),
                       world_pitch_deg=SEED_PITCH, size_deg=PATCH_DEG),
             TrackSeed(t=2.8, world_yaw_deg=_subject_world_yaw(2.8),
                       world_pitch_deg=SEED_PITCH, size_deg=PATCH_DEG)]
    with EquirectVideoCrops(occ_src) as provider:
        times = stride_sample_times(0.0, DUR, FPS, hz=10.0)
        res = track_subject_with_reseeds(
            provider, seeds, t_s, q_w, times, bridge_max_gap_s=0.5)
    s = res.samples
    spans = lost_spans(s)
    print(f"\nocclusion+bridge cap 0.5s: lost spans {spans}, "
          f"n_bridged={res.stats.n_bridged}")
    # The occlusion (1.2-2.7 s) bracket is ~1.7 s wide: refused.
    assert res.stats.n_bridged == 0
    assert bridged_spans(s) == []
    assert any(a <= OCC[0] + 0.3 and b >= OCC[1] - 0.3 for a, b in spans)
    # Samples after the re-seed lock again on the true subject.
    assert all(not x.lost for x in s if x.t >= 2.8)
    errs = _gt_errors([x for x in s if x.t >= 2.8])
    assert len(errs) and np.median(errs) < 2.0


def test_join_segments_fills_gap_with_lost_hold_last():
    from steadycut.framing.subject_tracker import (
        TrackSample, join_track_segments, lost_spans)
    def s(t, yaw, lost=False):
        return TrackSample(t, yaw, 1.0, 0.0 if lost else 0.9, lost)
    seg1 = [s(0.0, 10.0), s(0.1, 11.0)]
    seg2 = [s(0.5, 20.0), s(0.55, 21.0)]          # 0.55: off-grid seed time
    joined = join_track_segments(
        [seg1, seg2], sample_times=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    # Grid times no segment carries are explicit lost gap samples
    # holding the last preceding direction; the off-grid sample and
    # the grid time after the joined span behave as documented. The
    # last sample before the later seed (t=0.1) is also lost: the
    # seed boundary is an identity break by construction, so the gap
    # span starts there even though that sample was accepted in its
    # own segment (angles kept, conf 0).
    assert [(round(x.t, 2), x.yaw_deg, x.lost) for x in joined] == [
        (0.0, 10.0, False), (0.1, 11.0, True),
        (0.2, 11.0, True), (0.3, 11.0, True), (0.4, 11.0, True),
        (0.5, 20.0, False), (0.55, 21.0, False)]
    assert lost_spans(joined) == [(0.1, 0.4)]
    assert joined[1].conf == 0.0
    # Without a grid the seam marking still applies: no join presents
    # a later seed as continuous lock with the previous segment.
    assert [(x.t, x.lost) for x in join_track_segments([seg1, seg2])] == [
        (0.0, False), (0.1, True), (0.5, False), (0.55, False)]
    # Adjacent segments (no gap at all): the boundary alone must
    # still be visible -- one lost sample at the seam.
    adj = join_track_segments(
        [[s(0.0, 10.0), s(0.1, 11.0)], [s(0.2, 30.0), s(0.3, 31.0)]])
    assert [(x.t, x.lost) for x in adj] == [
        (0.0, False), (0.1, True), (0.2, False), (0.3, False)]
    assert lost_spans(adj) == [(0.1, 0.1)]
    # An already-lost seam sample is left exactly as recorded.
    seg_lost = [s(0.0, 10.0), s(0.1, 11.0, lost=True)]
    assert join_track_segments([seg_lost, seg2])[1] == seg_lost[1]
    for bad in ([seg1, [s(0.1, 99.0)]], [[s(0.1, 1.0), s(0.1, 2.0)]]):
        with pytest.raises(ValueError):
            join_track_segments(bad)


def test_bridge_slerp_wrap_pole_cap_and_unbounded():
    """Bridge units: vector slerp (not yaw/pitch lerp) across the
    +-180 wrap and over the pole; duration cap and unbounded
    (leading/trailing) spans stay lost; input not mutated."""
    from steadycut.framing.subject_tracker import (
        BRIDGED_CONF, TrackSample, bridge_lost_spans, bridged_spans,
        lost_spans)

    def s(t, yaw, pitch=0.0, lost=False):
        return TrackSample(t, yaw, pitch, 0.0 if lost else 0.9, lost)

    def ang_err(a, yaw, pitch):
        from steadycut.framing.subject_coords import yaw_pitch_to_dir
        da = yaw_pitch_to_dir(a.yaw_deg, a.pitch_deg)
        db = yaw_pitch_to_dir(yaw, pitch)
        return float(np.degrees(np.arccos(np.clip(da @ db, -1, 1))))

    # +-180 wrap: 170 -> -170, midpoint must be yaw 180 (20 deg apart
    # the short way), not yaw 0 (340 deg the long way).
    wrap = [s(0.0, 170.0), s(0.5, 0.0, lost=True), s(1.0, -170.0)]
    out = bridge_lost_spans(wrap, max_gap_s=5.0)
    assert out[1].bridged and not out[1].lost
    assert out[1].conf == BRIDGED_CONF
    assert ang_err(out[1], 180.0, 0.0) < 1e-6
    assert wrap[1].lost and not wrap[1].bridged  # input untouched
    assert bridged_spans(out) == [(0.5, 0.5)] and lost_spans(out) == []

    # Pole: (yaw 0, pitch 80) -> (yaw 180, pitch 80) are 20 deg apart
    # over the pole; the slerp midpoint is the pole itself. A
    # yaw/pitch lerp would read (90, 80), ~10 deg away.
    pole = [s(0.0, 0.0, 80.0), s(0.5, 0.0, lost=True), s(1.0, 180.0, 80.0)]
    out = bridge_lost_spans(pole, max_gap_s=5.0)
    assert abs(out[1].pitch_deg - 90.0) < 1e-6
    assert ang_err(out[1], 90.0, 80.0) > 5.0  # the lerp answer is far

    # Cap: bracket wider than max_gap_s stays lost, however smooth.
    wide = [s(0.0, 0.0), s(3.0, 0.0, lost=True), s(6.0, 10.0)]
    out = bridge_lost_spans(wide, max_gap_s=5.0)
    assert out[1].lost and not out[1].bridged
    assert lost_spans(out) == [(3.0, 3.0)]
    # Exactly at the cap bridges (bracket interval == max_gap_s).
    edge = [s(0.0, 0.0), s(2.5, 0.0, lost=True), s(5.0, 10.0)]
    assert bridge_lost_spans(edge, max_gap_s=5.0)[1].bridged

    # Unbounded runs (leading/trailing) never bridge: no measurement
    # on one side means no chord to interpolate along.
    unb = [s(0.0, 0.0, lost=True), s(1.0, 10.0), s(2.0, 0.0, lost=True),
           s(3.0, 20.0, lost=True)]
    out = bridge_lost_spans(unb, max_gap_s=5.0)
    assert [x.lost for x in out] == [True, False, True, True]
    assert bridged_spans(out) == []

    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            bridge_lost_spans(wrap, max_gap_s=bad)
    with pytest.raises(ValueError):
        bridge_lost_spans([s(0.0, 0.0), s(0.0, 1.0)], max_gap_s=5.0)


def test_bridge_pitched_great_circle_discriminates_yaw_pitch_lerp():
    """Behavioural discriminator (R4): a pitched (70 deg) span whose
    ground truth is the great circle between its brackets. Sphere
    slerp bridges it to <0.01 deg; a yaw/pitch lerp between the same
    brackets -- the pre-bridge render interpolation across a lost
    span, and the equator torn fixture's blind spot (slerp and lerp
    coincide there) -- errs up to ~1.89 deg. Replacing the bridge
    with a yaw/pitch lerp therefore fails this test on behaviour,
    not on import. Explicit cap only (no derived default)."""
    import math as _math

    from steadycut.framing.subject_coords import (
        dir_to_yaw_pitch, yaw_pitch_to_dir)
    from steadycut.framing.subject_tracker import (
        TrackSample, bridge_lost_spans)

    def slerp_gt(a, b, frac):
        # Independent vector slerp (not the module's helper).
        dot = float(np.clip(a @ b, -1.0, 1.0))
        th = _math.acos(dot)
        st = _math.sin(th)
        if st < 1e-12:
            return a
        d = (_math.sin((1.0 - frac) * th) / st) * a \
            + (_math.sin(frac * th) / st) * b
        return d / np.linalg.norm(d)

    def ang_err_dir(d1, d2):
        return float(np.degrees(np.arccos(np.clip(d1 @ d2, -1, 1))))

    yaw0, yaw1, pitch = 64.0, 116.0, 70.0
    a_dir = yaw_pitch_to_dir(yaw0, pitch)
    b_dir = yaw_pitch_to_dir(yaw1, pitch)
    fracs = (0.25, 0.5, 0.75)
    samples = [TrackSample(0.0, yaw0, pitch, 0.9, False)]
    samples += [TrackSample(2.6 * f, 0.0, 0.0, 0.0, True) for f in fracs]
    samples.append(TrackSample(2.6, yaw1, pitch, 0.9, False))
    out = bridge_lost_spans(samples, max_gap_s=3.0)
    bridged = out[1:-1]
    assert all(x.bridged and not x.lost for x in bridged)
    bridge_errs, lerp_errs = [], []
    for x, f in zip(bridged, fracs):
        gt = slerp_gt(a_dir, b_dir, f)
        got = yaw_pitch_to_dir(x.yaw_deg, x.pitch_deg)
        bridge_errs.append(ang_err_dir(got, gt))
        lerp = yaw_pitch_to_dir(yaw0 + (yaw1 - yaw0) * f, pitch)
        lerp_errs.append(ang_err_dir(lerp, gt))
        # Sanity: GT yaw/pitch of the midpoint is not constant pitch.
        if f == 0.5:
            _gy, gp = dir_to_yaw_pitch(gt)
            assert gp > pitch + 1.0
    print(f"\npitch70 bridge errs {bridge_errs}, lerp errs {lerp_errs}")
    assert max(bridge_errs) < 0.01
    assert max(lerp_errs) > 1.5  # the fixture discriminates lerp vs slerp
    # No derived default cap: omitting max_gap_s refuses at call time.
    with pytest.raises(TypeError):
        bridge_lost_spans(samples)


def test_join_bridge_opt_in_bridges_seed_boundary_gap():
    """Join + bridge: default (no cap) preserves the identity-break
    lost marking; with a cap the same boundary gap becomes bridged
    slerp samples, conf reduced, spans reported separately."""
    from steadycut.framing.subject_tracker import (
        BRIDGED_CONF, TrackSample, bridged_spans, join_track_segments,
        lost_spans)

    def s(t, yaw, lost=False):
        return TrackSample(t, yaw, 1.0, 0.0 if lost else 0.9, lost)

    seg1 = [s(0.0, 10.0), s(0.1, 11.0)]
    seg2 = [s(0.5, 20.0), s(0.55, 21.0)]
    grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    plain = join_track_segments([seg1, seg2], sample_times=grid)
    assert lost_spans(plain) == [(0.1, 0.4)] and bridged_spans(plain) == []

    bridged = join_track_segments([seg1, seg2], sample_times=grid,
                                  bridge_max_gap_s=5.0)
    assert lost_spans(bridged) == []
    assert bridged_spans(bridged) == [(0.1, 0.4)]
    mid = [x for x in bridged if x.bridged]
    assert len(mid) == 4
    assert all(x.conf == BRIDGED_CONF and not x.lost for x in mid)
    # Slerp between the bracketing accepted samples (t=0 yaw 10 and
    # t=0.5 yaw 20, same pitch): yaw rises monotonically 10 -> 20.
    yaws = [x.yaw_deg for x in bridged]
    assert yaws == sorted(yaws)
    assert mid[0].yaw_deg == pytest.approx(12.0, abs=0.6)
    # Wider than the cap: the boundary gap stays lost.
    refused = join_track_segments([seg1, seg2], sample_times=grid,
                                  bridge_max_gap_s=0.4)
    assert lost_spans(refused) == [(0.1, 0.4)]
    assert bridged_spans(refused) == []


def test_reseed_runner_resumes_only_at_manual_seed():
    """Fake-tracker re-seed: segment 1 fails and stays lost; only the
    manual seed at t=0.5 resumes tracking, as one joined v1 track."""
    from steadycut.framing.subject_tracker import (
        TrackSeed, lost_spans, seed_box_in_crop, track_subject_with_reseeds)
    t_s = np.arange(0, 200) / 100.0
    q_w = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(t_s), 1))
    bw = seed_box_in_crop(6.0, (256, 256), 60.0)[2]
    centre = (128 - bw // 2, 128 - bw // 2, bw, bw)

    class FailAtSecond(_FakeTracker):
        def __init__(self):
            super().__init__([])
            self.calls = 0

        def update(self, crop):
            self.calls += 1
            if self.calls == 2:
                return False, (0, 0, 10, 10)
            return True, centre

    trackers = [FailAtSecond(), _FakeTracker([centre] * 10)]
    seeds = [TrackSeed(0.0, 10.0, 0.0, 6.0), TrackSeed(0.5, 20.0, 0.0, 6.0)]
    res = track_subject_with_reseeds(
        _RecordingProvider(), seeds, t_s, q_w, [i / 10 for i in range(11)],
        tracker_factory=lambda: trackers.pop(0))
    s = res.samples
    assert [round(x.t, 1) for x in s] == [i / 10 for i in range(11)]
    assert not s[0].lost and not s[1].lost
    assert [x.lost for x in s[2:5]] == [True, True, True]
    assert lost_spans(s) == [(0.2, 0.4)]
    # Gap samples hold the last accepted (pre-loss) direction.
    assert all(x.yaw_deg == s[1].yaw_deg for x in s[2:5])
    assert not s[5].lost and s[5].yaw_deg == pytest.approx(20.0)
    # The recording provider ignores the requested centre, so each
    # scripted centre box reads a fixed sub-degree offset from the
    # new seed direction; the samples are accepted and stay near it.
    assert all(not x.lost and abs(x.yaw_deg - 20.0) < 1.0
               for x in s[5:])
    with pytest.raises(ValueError):
        track_subject_with_reseeds(
            _RecordingProvider(), list(reversed(seeds)), t_s, q_w,
            [i / 10 for i in range(11)],
            tracker_factory=lambda: _FakeTracker([]))
    with pytest.raises(ValueError):
        track_subject_with_reseeds(
            _RecordingProvider(), [TrackSeed(0.5, 20.0, 0.0, 6.0)],
            t_s, q_w, [i / 10 for i in range(11)],
            tracker_factory=lambda: _FakeTracker([]))


def test_ambiguity_gate_loses_on_near_rival_patch_only():
    """Two identical patches: a rival one width away (about to merge)
    loses the sample; the same rival two widths away does not. With
    the gate disabled the near rival is accepted -- appearance/NCC
    alone cannot tell the patches apart, by construction."""
    from steadycut.framing.subject_tracker import (
        TrackSeed, seed_box_in_crop, track_subject)
    t_s = np.arange(0, 200) / 100.0
    q_w = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(t_s), 1))
    bw = seed_box_in_crop(6.0, (256, 256), 60.0)[2]
    centre = (128 - bw // 2, 128 - bw // 2, bw, bw)
    patch = cv2.cvtColor(cv2.resize(_texture(), (bw, bw)),
                         cv2.COLOR_GRAY2BGR)

    class TwoPatchProvider:
        def __init__(self, dx):
            self.dx = dx

        def crop(self, t, yaw_body, pitch_body, crop_hw=(256, 256), fov=60.0):
            img = np.zeros((256, 256, 3), np.uint8)
            y, x = centre[1], centre[0]
            img[y:y + bw, x:x + bw] = patch
            img[y:y + bw, x + self.dx:x + self.dx + bw] = patch
            return img

    seed = TrackSeed(t=0.0, world_yaw_deg=0.0, world_pitch_deg=0.0,
                     size_deg=6.0)
    near = track_subject(TwoPatchProvider(bw), seed, t_s, q_w, [0.0, 0.1],
                         tracker_factory=lambda: _FakeTracker([centre]))
    assert near.samples[1].lost
    near_off = track_subject(
        TwoPatchProvider(bw), seed, t_s, q_w, [0.0, 0.1],
        tracker_factory=lambda: _FakeTracker([centre]),
        rival_match_min=None)
    assert not near_off.samples[1].lost
    far = track_subject(TwoPatchProvider(100), seed, t_s, q_w, [0.0, 0.1],
                        tracker_factory=lambda: _FakeTracker([centre]))
    assert not far.samples[1].lost


# ------------------------------------------------- falsifier: crossing (T3)
def _cross_yaw_a(t):
    return 6.0 + 10.0 * t


def _cross_yaw_b(t):
    return 46.0 - 10.0 * t


def _cross_frame(t, tex):
    """Sphere frame with both skiers at the SAME texture (B in front).

    A and B move at +-10 deg/s in world yaw and coincide at
    CROSS_TCROSS; same appearance by construction, so no appearance
    gate can tell them apart -- only lost semantics can.
    """
    from steadycut.framing.subject_coords import yaw_pitch_to_dir
    cols, rows = 2048, 1024
    img = np.zeros((rows, cols), np.uint8)
    for yaw in (_cross_yaw_a(t), _cross_yaw_b(t)):
        d = _rot_y(-_theta(t)) @ yaw_pitch_to_dir(yaw, SEED_PITCH)
        lon = np.degrees(np.arctan2(d[0], d[2]))
        lat = np.degrees(np.arcsin(d[1]))
        pw = int(PATCH_DEG / 360.0 * cols)
        ph = int(PATCH_DEG / 180.0 * rows)
        cx = int((lon + 180.0) / 360.0 * cols) % cols
        cy = int((90.0 - lat) / 180.0 * rows)
        patch = cv2.resize(tex, (pw, ph))
        y0 = cy - patch.shape[0] // 2
        x0 = cx - patch.shape[1] // 2
        img[y0:y0 + patch.shape[0], x0:x0 + patch.shape[1]] = patch
    return img


@pytest.fixture(scope="module")
def cross_scene(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("t3cross")
    tex = _texture()
    src = tmp / "cross.mp4"
    _write_video(src, [_cross_frame(k / FPS, tex)
                       for k in range(int(CROSS_DUR * FPS) + 2)],
                 2048, 1024)
    return src, _telemetry(CROSS_DUR), tex


def _cross_errs(samples, yaw_fn):
    from steadycut.framing.subject_coords import yaw_pitch_to_dir
    errs = []
    for s in samples:
        if s.lost:
            continue
        gt = yaw_pitch_to_dir(yaw_fn(s.t), SEED_PITCH)
        got = yaw_pitch_to_dir(s.yaw_deg, s.pitch_deg)
        errs.append(float(np.degrees(np.arccos(np.clip(gt @ got, -1, 1)))))
    return np.asarray(errs)


def _track_cross(src, imu, seeds, **kwargs):
    from steadycut.framing.subject_tracker import (
        EquirectVideoCrops, stride_sample_times, track_subject_with_reseeds)
    t_s, q_w = _attitudes(imu)
    times = stride_sample_times(0.0, CROSS_DUR, FPS, hz=10.0)
    with EquirectVideoCrops(src) as provider:
        return track_subject_with_reseeds(provider, seeds, t_s, q_w, times,
                                          **kwargs)


def _cross_seeds():
    from steadycut.framing.subject_tracker import TrackSeed
    return [TrackSeed(t=0.0, world_yaw_deg=_cross_yaw_a(0.0),
                      world_pitch_deg=SEED_PITCH, size_deg=PATCH_DEG),
            TrackSeed(t=RESEED_T, world_yaw_deg=_cross_yaw_a(RESEED_T),
                      world_pitch_deg=SEED_PITCH, size_deg=PATCH_DEG)]


def _base_pts_for(src, imu, dur):
    from steadycut.core.pipeline import build_gyro_path
    from steadycut.ingest import telemetry as tele_mod
    from steadycut.testing.synthetic_profile import make_spec
    orig = tele_mod.read_telemetry
    tele_mod.read_telemetry = lambda path, profile=None: imu
    try:
        return build_gyro_path(make_spec(src, dur),
                               stamp_offset_ms=OFFSET_MS)
    finally:
        tele_mod.read_telemetry = orig


def _judge_centre_window(rendered_path, tex, frames):
    """Angular offset of the patch nearest the output centre.

    Both skiers share one texture, so the global template maximum
    cannot name the seeded skier; identity is established upstream
    by the tracker-vs-GT errors. This judge only measures how far
    the centre-most patch sits from the delivered centre, over the
    given frames.
    """
    from steadycut.testing import synthetic_scene as scn
    tmpl = cv2.resize(tex, (58, 58))
    errs = []
    for k in frames:
        frame = scn.read_frame(rendered_path, k)
        gray = frame if frame.ndim == 2 else cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
        work = res.copy()
        peaks = []
        for _ in range(4):
            _mn, maxv, _ml, maxl = cv2.minMaxLoc(work)
            if maxv < 0.45:
                break
            peaks.append((maxl[0] + 29.0, maxl[1] + 29.0))
            cv2.circle(work, maxl, 60, -9.0, -1)
        if not peaks:
            continue
        px, py = min(peaks, key=lambda p: (p[0] - 480.0) ** 2
                     + (p[1] - 360.0) ** 2)
        ray = np.array([(px - 480.0) / (480.0 / np.tan(np.radians(60.0))),
                        -(py - 360.0) / (360.0 / np.tan(np.radians(45.0))),
                        1.0])
        ray /= np.linalg.norm(ray)
        errs.append(float(np.degrees(np.arccos(np.clip(ray[2], -1, 1)))))
    return np.asarray(errs)


@pytest.fixture(scope="module")
def cross_stack(cross_scene, nano_weights, tmp_path_factory):
    src, imu, tex = cross_scene
    tmp = tmp_path_factory.mktemp("t3crossstack")
    res = _track_cross(src, imu, _cross_seeds())
    from steadycut.framing.subject_tracker import write_track
    from steadycut.testing.synthetic_profile import AXIS
    track_path = write_track(tmp / "track.json", res.samples)
    base = _base_pts_for(src, imu, CROSS_DUR)
    pts_aimed, n, cov, _covered, spans = _subject_aimed(
        base, track_path, imu, AXIS, OFFSET_MS)
    from steadycut.render.reframe import render
    def _render(pts, name):
        out = tmp / name
        render(src, out, pts, size=(960, 720), input_projection="equirect",
               input_fov=360.0, dual_stream=False, start=0.0,
               duration=CROSS_DUR, preset="ultrafast")
        return out
    rendered = _render(pts_aimed, "aimed.mp4")
    rendered_noaim = _render(base, "noaim.mp4")
    return res, rendered, rendered_noaim, tex, n, spans


def test_crossing_lost_then_manual_reseed_joins_correct_skier(
        cross_scene, cross_stack, nano_weights):
    """T3 identity falsifier (pre-registered): at a same-appearance
    crossing the segment must go lost before the merge, stay lost
    with no seed, and the manual re-seed on the correct skier must
    recover it. Controls below prove the falsifier has teeth: with
    the ambiguity gate off the single track switches identity and
    presents continuous (error vs the seeded skier reaches tens of
    degrees), and a re-seed on the wrong skier recovers the wrong
    identity -- either presented as the joined track must fail."""
    from steadycut.framing.subject_tracker import (
        EquirectVideoCrops, TrackSeed, lost_spans, stride_sample_times,
        track_subject)
    src, imu, _tex = cross_scene
    res, _r, _rn, _tex2, _n, _spans = cross_stack
    s = res.samples
    first_lost = next(x.t for x in s if x.lost)
    gap_n = sum(1 for x in s if x.lost)
    pre = _cross_errs([x for x in s if x.t < first_lost], _cross_yaw_a)
    post = _cross_errs([x for x in s if x.t >= RESEED_T], _cross_yaw_a)
    post_b = _cross_errs([x for x in s if x.t >= RESEED_T], _cross_yaw_b)
    print(f"\ncrossing: first lost t={first_lost:.2f} (crossing at "
          f"{CROSS_TCROSS}), lost span {lost_spans(s)}, gap samples "
          f"{gap_n}; pre-lost err vs A med {np.median(pre):.3f} max "
          f"{pre.max():.3f}; post-re-seed err vs A med "
          f"{np.median(post):.3f} max {post.max():.3f}, vs B at last "
          f"sample {post_b[-1]:.2f}; ms/sample med "
          f"{res.stats.sample_ms_median:.1f}")
    # Lost at the crossing approach, before the patches merge
    # (separation 16 deg at t=1.2), and terminal until the re-seed.
    assert 1.0 <= first_lost <= 1.6
    assert all(x.lost for x in s if first_lost <= x.t < RESEED_T)
    assert lost_spans(s) == [(first_lost, RESEED_T - 0.1)]
    last_acc = [x for x in s if not x.lost and x.t < RESEED_T][-1]
    assert all(x.yaw_deg == last_acc.yaw_deg
               and x.pitch_deg == last_acc.pitch_deg for x in s if x.lost)
    assert np.median(pre) < 2.0 and pre.max() < 2.0
    # Re-seed recovery against the seeded skier's ground truth.
    assert np.median(post) < 2.0 and post.max() < 2.0
    assert post_b[-1] > 20.0

    # No seed, no re-acquisition: a gated single-seed run stays lost
    # to the end although both skiers remain in the crop.
    seed_a = TrackSeed(t=0.0, world_yaw_deg=_cross_yaw_a(0.0),
                       world_pitch_deg=SEED_PITCH, size_deg=PATCH_DEG)
    t_s, q_w = _attitudes(imu)
    times = stride_sample_times(0.0, CROSS_DUR, FPS, hz=10.0)
    with EquirectVideoCrops(src) as provider:
        single = track_subject(provider, seed_a, t_s, q_w, times)
    assert all(x.lost for x in single.samples if x.t >= first_lost)

    # Mutation control: with the ambiguity gate off, the same scene
    # switches identity and stays "locked" -- the continuous wrong
    # track this falsifier exists to reject.
    with EquirectVideoCrops(src) as provider:
        switched = track_subject(provider, seed_a, t_s, q_w, times,
                                 rival_match_min=None)
    assert switched.stats.n_lost == 0
    err_a_end = _cross_errs(switched.samples[-1:], _cross_yaw_a)[0]
    err_b_end = _cross_errs(switched.samples[-1:], _cross_yaw_b)[0]
    print(f"\ngate-off control: err vs A {err_a_end:.2f} deg, vs B "
          f"{err_b_end:.2f} deg at t={switched.samples[-1].t}")
    assert err_a_end > 20.0 and err_b_end < 2.0

    # Wrong-identity control: a re-seed on skier B recovers B, whose
    # error against the seeded skier A is the separation (20 deg at
    # the re-seed) -- the joined-correct assertions above fail on it.
    seed_b = TrackSeed(t=RESEED_T, world_yaw_deg=_cross_yaw_b(RESEED_T),
                       world_pitch_deg=SEED_PITCH, size_deg=PATCH_DEG)
    wrong = _track_cross(src, imu, [_cross_seeds()[0], seed_b])
    wrong_post = _cross_errs([x for x in wrong.samples if x.t >= RESEED_T],
                             _cross_yaw_a)
    print(f"\nwrong re-seed control: post-seed err vs A med "
          f"{np.median(wrong_post):.2f} deg")
    assert np.median(wrong_post) > 15.0


def test_crossing_stack_reseeded_subject_centred_in_rendered_pixels(
        cross_stack):
    """Stack: seed -> tracker -> crossing lost -> manual re-seed ->
    joined v1 track -> absolute aim -> rendered pixels. The lost
    gap is reported by the aim consumer's spans; after the re-seed
    the seeded skier is centred in the delivered frames."""
    from steadycut.framing.subject_tracker import lost_spans
    res, rendered, rendered_noaim, tex, n_anchors, spans = cross_stack
    accepted = [x for x in res.samples if not x.lost]
    print(f"\ncrossing stack: {n_anchors} anchors, spans {spans}")
    assert n_anchors == len(accepted)
    assert spans == lost_spans(res.samples)
    assert len(spans) == 1 and spans[0][0] < CROSS_TCROSS < spans[0][1] + 0.1
    frames = list(range(int(RESEED_T * FPS) + 3, int(CROSS_DUR * FPS), 5))
    centre = _judge_centre_window(rendered, tex, frames)
    print(f"\npost-re-seed rendered centre errs deg: {np.round(centre, 3)}")
    assert len(centre) >= 4
    assert np.median(centre) < 1.0 and centre.max() < 2.0
    noaim = _judge_centre_window(rendered_noaim, tex, frames)
    print(f"\nno-aim centre errs deg: {np.round(noaim, 3)}")
    assert len(noaim) >= 4 and np.median(noaim) > 2.0


def test_midlock_reseed_on_other_skier_is_visible_break(
        cross_scene, nano_weights, tmp_path):
    """Seed boundary by construction: a manual re-seed on skier B at
    t=1.0 while segment A is still locked (pre-gate) must not join as
    an unflagged locked-to-locked step. On the pre-fix join this
    probe showed a ~20.6 deg accepted-to-accepted step at the seam
    with no lost sample, span, or cert entry; here the last sample
    before the seed is lost, so the break appears in `lost_spans`,
    in the aim consumer's spans (the cert feeder), and no two
    adjacent accepted samples straddle the seam."""
    from steadycut.framing.subject_coords import yaw_pitch_to_dir
    from steadycut.framing.subject_tracker import (
        TrackSeed, lost_spans, track_to_aim_anchors, write_track)
    from steadycut.testing.synthetic_profile import AXIS
    src, imu, _tex = cross_scene
    reseat_t = 1.0
    seeds = [TrackSeed(t=0.0, world_yaw_deg=_cross_yaw_a(0.0),
                       world_pitch_deg=SEED_PITCH, size_deg=PATCH_DEG),
             TrackSeed(t=reseat_t, world_yaw_deg=_cross_yaw_b(reseat_t),
                       world_pitch_deg=SEED_PITCH, size_deg=PATCH_DEG)]
    res = _track_cross(src, imu, seeds)
    s = res.samples
    seam_i = next(i for i, x in enumerate(s) if abs(x.t - reseat_t) < 1e-9)
    prev, seed_s = s[seam_i - 1], s[seam_i]
    step = float(np.degrees(np.arccos(np.clip(
        yaw_pitch_to_dir(prev.yaw_deg, prev.pitch_deg)
        @ yaw_pitch_to_dir(seed_s.yaw_deg, seed_s.pitch_deg), -1, 1))))

    def _step(a, b):
        return float(np.degrees(np.arccos(np.clip(
            yaw_pitch_to_dir(a.yaw_deg, a.pitch_deg)
            @ yaw_pitch_to_dir(b.yaw_deg, b.pitch_deg), -1, 1))))
    adj_steps = [_step(a, b) for a, b in zip(s, s[1:])
                 if not a.lost and not b.lost]
    print(f"\nmid-lock re-seed on B@{reseat_t}: seam step {step:.2f} deg "
          f"prev t={prev.t} lost={prev.lost} conf={prev.conf} "
          f"seed lost={seed_s.lost}; lost_spans={lost_spans(s)}; "
          f"max adjacent accepted step {max(adj_steps):.2f} deg")
    # The seam step is real (B is ~20 deg from A here) and was a
    # locked-to-locked step pre-fix; post-fix the pre-seed sample is
    # lost (angles kept, conf 0) and the seed sample opens segment B.
    assert step > 15.0
    assert prev.lost and prev.conf == 0.0
    assert abs(prev.t - (reseat_t - 0.1)) < 1e-9
    assert not seed_s.lost
    assert lost_spans(s)[0] == (prev.t, prev.t)
    assert max(adj_steps) < 5.0
    # The re-seed really landed on B (error vs B small where accepted).
    post_b = _cross_errs([x for x in s if x.t >= reseat_t], _cross_yaw_b)
    assert len(post_b) >= 1 and np.median(post_b) < 2.0
    # Aim consumer (the cert feeder): the seam sample carries no
    # anchor, and its spans -- what lands in
    # subject_track_lost_spans_s -- start at the seam.
    assert all(abs(t - prev.t) > 1e-9
               for t, _y, _p in track_to_aim_anchors(s))
    track_path = write_track(tmp_path / "midlock.json", s)
    base = _base_pts_for(src, imu, CROSS_DUR)
    _pts, n_anchors, _cov, _covered, spans = _subject_aimed(
        base, track_path, imu, AXIS, OFFSET_MS)
    print(f"\nmid-lock aim: {n_anchors} anchors, spans {spans}")
    assert spans == lost_spans(s)
    assert spans[0] == (prev.t, prev.t)
    assert n_anchors == sum(1 for x in s if not x.lost)


def test_real_crossing_pair_if_labelled():
    """Real-crop crossing segment, only if the T0 fixtures label a
    second skier. They do not (single-subject helmet labels), so
    this skips with reason instead of inventing a pair."""
    labels_path = Path(os.environ.get(
        "STEADYCUT_T3_LABELS",
        str(REPO / "experiments" / "subject_tracking_labels.json")))
    if not labels_path.exists():
        pytest.skip(f"no labelled fixtures at {labels_path}")
    rows = json.loads(labels_path.read_text())
    has_pair = any(
        any(k in row for k in ("helmet2", "subject2", "second_subject",
                               "pair"))
        or (isinstance(row.get("subjects"), list)
            and len(row["subjects"]) > 1)
        for row in rows)
    if not has_pair:
        pytest.skip("T0 fixtures label a single skier (one helmet per "
                    "frame, no second-subject labels): no labelled "
                    "crossing pair exists to track")


# --------------------------------------------------------- falsifier: seam
def _dual_frame(t, sphere_tex):
    """Dual-fisheye frame from the sphere convention (test-local maps).

    Independent of the provider: each lens pixel inverts equidistant
    about its circle (front: dir=(ox, -oy, +) normalised by inc;
    back: (-ox, -oy, -)), then samples the sphere scene at that BODY
    direction (camera static in this scene, BODY == WORLD).
    """
    from steadycut.framing.subject_coords import yaw_pitch_to_dir
    cols, rows = 2048, 1024
    # Lit background (32, not black): fit_lens_circle finds the rim as
    # the first dark pixel from inside, as on real LRV content.
    sphere = np.full((rows, cols), 32, np.uint8)
    yaw = 70.0 + 40.0 * (t / DUR)
    d = yaw_pitch_to_dir(yaw, 0.0)
    lon = np.degrees(np.arctan2(d[0], d[2]))
    cx = int((lon + 180.0) / 360.0 * cols) % cols
    cy = rows // 2
    pw, ph = 68, 68
    patch = cv2.resize(sphere_tex, (pw, ph))
    sphere[cy - ph // 2:cy + ph // 2, cx - pw // 2:cx + pw // 2] = patch

    half = 832
    C, R = half // 2, half // 2 - 16
    ys, xs = np.mgrid[0:half, 0:half].astype(float)
    ox, oy = xs - C, ys - C
    rho = np.hypot(ox, oy)
    frames = []
    # Fixture geometry matches the provider's lens defaults
    # (LRV_HALF_FOV_DEG): the generator inverts equidistant about
    # each lens circle with that lens's half-FOV, so generator and
    # provider agree by construction rather than by per-test tuning.
    from steadycut.framing.subject_tracker import LRV_HALF_FOV_DEG
    for back in (False, True):
        inc = rho / R * np.radians(LRV_HALF_FOV_DEG[back])
        s = np.where(rho > 1e-9, np.sin(inc) / np.maximum(rho, 1e-9), 0.0)
        dx = (-ox if back else ox) * s
        dy = -oy * s
        dz = np.where(back, -np.cos(inc), np.cos(inc))
        az = np.degrees(np.arctan2(dx, dz))
        el = np.arcsin(np.clip(dy, -1, 1))
        # Same sphere-x convention as the patch placement above:
        # x = (lon + 180) / 360 * cols (sphere layout).
        mx = (((az + 180.0) % 360.0) / 360.0 * cols).astype(np.float32)
        my = ((0.5 - el / np.pi) * rows).astype(np.float32)
        lens = cv2.remap(sphere, mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        lens[rho > R] = 0
        frames.append(lens)
    return np.hstack(frames)


def _dual_frame_dir(d_provider, sphere_tex):
    """Like `_dual_frame`, but the patch sits at PROVIDER direction
    `d_provider` (the sphere the generator samples is indexed in
    provider coordinates, as in `_dual_frame`)."""
    cols, rows = 2048, 1024
    sphere = np.full((rows, cols), 32, np.uint8)
    lon = np.degrees(np.arctan2(d_provider[0], d_provider[2]))
    lat = np.degrees(np.arcsin(np.clip(d_provider[1], -1, 1)))
    cx = int((lon + 180.0) / 360.0 * cols) % cols
    cy = int((90.0 - lat) / 180.0 * rows)
    pw, ph = 68, 68
    patch = cv2.resize(sphere_tex, (pw, ph))
    sphere[cy - ph // 2:cy + ph // 2, cx - pw // 2:cx + pw // 2] = patch

    half = 832
    C, R = half // 2, half // 2 - 16
    ys, xs = np.mgrid[0:half, 0:half].astype(float)
    ox, oy = xs - C, ys - C
    rho = np.hypot(ox, oy)
    frames = []
    from steadycut.framing.subject_tracker import LRV_HALF_FOV_DEG
    for back in (False, True):
        inc = rho / R * np.radians(LRV_HALF_FOV_DEG[back])
        s = np.where(rho > 1e-9, np.sin(inc) / np.maximum(rho, 1e-9), 0.0)
        dx = (-ox if back else ox) * s
        dy = -oy * s
        dz = np.where(back, -np.cos(inc), np.cos(inc))
        az = np.degrees(np.arctan2(dx, dz))
        el = np.arcsin(np.clip(dy, -1, 1))
        mx = (((az + 180.0) % 360.0) / 360.0 * cols).astype(np.float32)
        my = ((0.5 - el / np.pi) * rows).astype(np.float32)
        lens = cv2.remap(sphere, mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        lens[rho > R] = 0
        frames.append(lens)
    return np.hstack(frames)


def test_lrv_seam_crossing_keeps_lock(nano_weights, tmp_path):
    from steadycut.framing.subject_coords import yaw_pitch_to_dir
    from steadycut.framing.subject_tracker import (
        DualFisheyeVideoCrops, TrackSeed, stride_sample_times, track_subject)
    tex = _texture()
    src = tmp_path / "dual.mp4"
    _write_video(src, [_dual_frame(k / FPS, tex)
                       for k in range(NFRAMES + 2)], 1664, 832)
    hz = 1000.0
    t_ = np.arange(int((DUR + 1) * hz)) / hz
    imu = Telemetry(time_s=t_, gyro=np.zeros((len(t_), 3)),
                    accel=np.column_stack([np.zeros(len(t_)),
                                           np.full(len(t_), 9.81),
                                           np.zeros(len(t_))]),
                    model="synthetic")
    from steadycut.framing.subject_coords import body_attitudes
    from steadycut.testing.synthetic_profile import AXIS
    t_s, q_w = body_attitudes(imu.time_s, imu.gyro, AXIS)
    seed = TrackSeed(t=0.0, world_yaw_deg=70.0, world_pitch_deg=0.0,
                     size_deg=PATCH_DEG)
    with DualFisheyeVideoCrops(src, body_to_crop=np.eye(3)) as provider:
        times = stride_sample_times(0.0, DUR, FPS, hz=10.0)
        res = track_subject(provider, seed, t_s, q_w, times)
    errs, steps = [], []
    prev = None
    for s in res.samples:
        gt = yaw_pitch_to_dir(70.0 + 40.0 * (s.t / DUR), 0.0)
        got = yaw_pitch_to_dir(s.yaw_deg, s.pitch_deg)
        errs.append(float(np.degrees(np.arccos(np.clip(gt @ got, -1, 1)))))
        if prev is not None:
            steps.append(abs(s.yaw_deg - prev))
        prev = s.yaw_deg
    print(f"\nseam: median err {np.median(errs):.3f} deg max "
          f"{max(errs):.3f}; max yaw step {max(steps):.3f} deg; "
          f"lost {res.stats.n_lost}")
    assert res.stats.n_lost == 0
    assert np.median(errs) < 2.0 and max(errs) < 5.0
    assert max(steps) < 5.0


def test_body_to_crop_for_profile():
    from types import SimpleNamespace

    from steadycut.framing.subject_tracker import body_to_crop_for_profile
    from steadycut.testing.synthetic_profile import SYNTH_PROFILE
    m = body_to_crop_for_profile(SYNTH_PROFILE)
    assert np.allclose(m, np.diag([-1.0, 1.0, -1.0]))
    front = SimpleNamespace(lens=SimpleNamespace(
        projection="dfisheye", stack_order="front_first"))
    assert np.allclose(body_to_crop_for_profile(front), np.eye(3))
    eq = SimpleNamespace(lens=SimpleNamespace(
        projection="equirect", stack_order="rear_first"))
    assert np.allclose(body_to_crop_for_profile(eq), np.eye(3))


def test_lens_pixel_body_dir_rear_first():
    from steadycut.framing.subject_tracker import (
        body_to_crop_for_profile, lens_pixel_body_dir)
    from steadycut.testing.synthetic_profile import SYNTH_PROFILE
    m = body_to_crop_for_profile(SYNTH_PROFILE)
    centre = lens_pixel_body_dir(416, 416, (416, 416, 416), 91.065,
                                 body_to_crop=m)
    assert np.allclose(centre, [0, 0, -1], atol=1e-9)
    plain = lens_pixel_body_dir(416, 416, (416, 416, 416), 91.065,
                                body_to_crop=np.eye(3))
    assert np.allclose(plain, [0, 0, 1], atol=1e-9)
    # No identity default: omitting body_to_crop must fail loudly.
    with pytest.raises(TypeError):
        lens_pixel_body_dir(416, 416, (416, 416, 416), 91.065)  # type: ignore[call-arg]


def test_lens_pixel_box_size_deg_native_px():
    from steadycut.framing.subject_tracker import lens_pixel_box_size_deg
    # f_eq = 100 px/rad: r = 100 * radians(half_fov).
    r = 100.0 * np.radians(91.065)
    circle = (416.0, 416.0, r)
    # Equidistant: side/f_eq = 1 rad = 57.2958 deg at f_eq=100.
    # The rectilinear 2*atan(50/100) = 53.1301 deg form is outside
    # the pin, as is any recourse to it for other sides.
    assert lens_pixel_box_size_deg(100.0, circle, 91.065) == pytest.approx(
        57.29577951308232, abs=1e-9)
    assert lens_pixel_box_size_deg(52.5, circle, 91.065) == pytest.approx(
        30.080284244368222, abs=1e-9)
    with pytest.raises(ValueError):
        lens_pixel_box_size_deg(0.0, circle, 91.065)
    with pytest.raises(ValueError):
        lens_pixel_box_size_deg(10.0, (416.0, 416.0, 0.0), 91.065)


def test_seed_from_lens_pixel_slerps_attitude():
    from steadycut.framing.subject_tracker import seed_from_lens_pixel
    # Coarse stamps: identity at t=0, +90 deg about BODY up (y) at
    # t=2. A centre pixel with identity body_to_crop is BODY +z; at
    # the midpoint the slerped attitude points it at yaw +45. A
    # nearest-sample lookup would land on yaw 0 or 90 instead.
    stamps = np.array([0.0, 2.0])
    q_w = np.array([[1.0, 0.0, 0.0, 0.0],
                    [np.cos(np.radians(45.0)), 0.0,
                     np.sin(np.radians(45.0)), 0.0]])
    seed = seed_from_lens_pixel(1.0, 416, 416, (416, 416, 416), 91.065,
                                body_to_crop=np.eye(3),
                                t_stamps=stamps, q_w=q_w, size_deg=12.0)
    assert seed.t == 1.0 and seed.size_deg == 12.0
    assert seed.world_yaw_deg == pytest.approx(45.0, abs=1e-6)
    assert seed.world_pitch_deg == pytest.approx(0.0, abs=1e-6)
    # Rear-first frame: the same centre pixel is BODY -z, at yaw 180
    # under the identity attitude at t=0.
    seed = seed_from_lens_pixel(0.0, 416, 416, (416, 416, 416), 91.065,
                                body_to_crop=np.diag([-1.0, 1.0, -1.0]),
                                t_stamps=stamps, q_w=q_w, size_deg=12.0)
    assert abs(seed.world_yaw_deg) == pytest.approx(180.0, abs=1e-6)
    assert seed.world_pitch_deg == pytest.approx(0.0, abs=1e-6)


def test_dual_fisheye_rear_first_track_aim_renders_subject_centre(
        nano_weights, tmp_path):
    """Rear-first X4 frame order: LRV-left (stream1) is the sphere-back lens.

    The LRV dual frame is the usual fixture (left half = provider
    front lens, subject at provider yaw 70 -> 110); on a rear-first
    body that lens is stream1, which the dfisheye stack feeds as the
    BACK input, so the subject's BODY yaw is provider yaw + 180. The
    provider is given the profile-derived BODY->provider rotation;
    tracking must then recover the subject in BODY yaw (-110 -> -70)
    and the aim must render the patch at the frame centre through
    the dfisheye stack [stream1, stream0]. Before the provider frame
    conversion (e359aaf5) this fails: crop centres are requested in
    the wrong frame and the tracked subject sits opposite.
    """
    from steadycut.framing.subject_coords import yaw_pitch_to_dir
    from steadycut.framing.subject_tracker import (
        DualFisheyeVideoCrops, TrackSeed, body_to_crop_for_profile,
        stride_sample_times, track_subject, write_track)
    from steadycut.testing.synthetic_profile import SYNTH_PROFILE

    tex = _texture()
    src = tmp_path / "dual.mp4"
    _write_video(src, [_dual_frame(k / FPS, tex)
                       for k in range(NFRAMES + 2)], 1664, 832)
    hz = 1000.0
    t_ = np.arange(int((DUR + 1) * hz)) / hz
    imu = Telemetry(time_s=t_, gyro=np.zeros((len(t_), 3)),
                    accel=np.column_stack([np.full(len(t_), 9.81),
                                           np.zeros(len(t_)),
                                           np.zeros(len(t_))]),
                    model="synthetic")
    from steadycut.framing.subject_coords import body_attitudes
    from steadycut.testing.synthetic_profile import AXIS
    t_s, q_w = body_attitudes(imu.time_s, imu.gyro, AXIS)
    seed = TrackSeed(t=0.0, world_yaw_deg=-110.0, world_pitch_deg=0.0,
                     size_deg=PATCH_DEG)
    m = body_to_crop_for_profile(SYNTH_PROFILE)
    with DualFisheyeVideoCrops(src, body_to_crop=m) as provider:
        times = stride_sample_times(0.0, DUR, FPS, hz=10.0)
        res = track_subject(provider, seed, t_s, q_w, times)
    errs = []
    for s in res.samples:
        gt = yaw_pitch_to_dir(-110.0 + 40.0 * (s.t / DUR), 0.0)
        got = yaw_pitch_to_dir(s.yaw_deg, s.pitch_deg)
        errs.append(float(np.degrees(np.arccos(np.clip(gt @ got, -1, 1)))))
    assert res.stats.n_lost == 0
    assert np.median(errs) < 2.0 and max(errs) < 5.0

    track_path = write_track(tmp_path / "track.json", res.samples)
    from steadycut.render.reframe import ControlPoint
    base = [ControlPoint(t=0.0, yaw=0.0, pitch=0.0, roll=0.0, fov=120.0),
            ControlPoint(t=DUR, yaw=0.0, pitch=0.0, roll=0.0, fov=120.0)]
    aim, n_anchors, _, _, _ = _subject_aimed(base, track_path, imu,
                                                  AXIS, 0.0)
    assert n_anchors > 0
    # Gate away from the provider-yaw-90 stitch seam (t=1.5 would put
    # the patch meridian-split across both lenses).
    t_mid = 0.75
    pt = min(aim, key=lambda p: abs(p.t - t_mid))

    # INSV-like dual stream: stream0 = back lens, stream1 = front lens
    # (rear-first stack [1, 0] into the dfisheye filter).
    f_mid = _dual_frame(t_mid, tex)
    back_png, front_png = tmp_path / "back.png", tmp_path / "front.png"
    cv2.imwrite(str(back_png), f_mid[:, 832:])
    cv2.imwrite(str(front_png), f_mid[:, :832])
    insv = tmp_path / "dual_stream.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-loop", "1", "-framerate", str(FPS), "-i", str(back_png),
         "-loop", "1", "-framerate", str(FPS), "-i", str(front_png),
         "-map", "0:v", "-map", "1:v", "-t", "1",
         "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p",
         str(insv)], check=True)
    from steadycut.core.pipeline import ClipSpec, render_path
    from steadycut.render.stitch import StitchSpec
    spec = ClipSpec(source=str(insv), start=0.0, duration=1.0,
                    framing_pitch=0.0, fov=120.0, size=(960, 720),
                    profile=SYNTH_PROFILE,
                    stitch=StitchSpec(method="legacy"))
    const = [ControlPoint(t=0.0, yaw=pt.yaw, pitch=pt.pitch,
                          roll=pt.roll, fov=120.0),
             ControlPoint(t=1.0, yaw=pt.yaw, pitch=pt.pitch,
                          roll=pt.roll, fov=120.0)]
    out_mp4 = tmp_path / "gate.mp4"
    render_path(spec, const, str(out_mp4))
    png = tmp_path / "gate.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "0.5",
                    "-i", str(out_mp4), "-frames:v", "1", str(png)],
                   check=True)
    frame = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    assert frame is not None and frame.shape == (720, 960)
    # Background is flat 31 grey; the patch texture is bright random.
    mask = (frame > 70).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            np.ones((5, 5), np.uint8))
    n_cc, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    assert n_cc > 1
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[big, cv2.CC_STAT_AREA])
    cx, cy = [float(v) for v in cents[big]]
    print(f"\nrear-first gate: patch area {area} at ({cx:.0f}, {cy:.0f})")
    assert area > 500
    assert abs(cx - 480) < 70 and abs(cy - 360) < 70


def test_rear_first_dual_fisheye_pitch_rate_conversion(nano_weights,
                                                       tmp_path):
    """Non-zero gyro: conversion must happen in BODY, per sample.

    The zero-gyro rear-first gate cannot distinguish converting the
    crop centre in the BODY frame from converting it in WORLD: at
    the identity attitude the two coincide. Here the body pitches
    at +20 deg/s about body x for the whole 3 s scene (60 deg swing)
    with a WORLD-fixed subject, so the provider-frame patch moves
    with the attitude. Pitch rotation anticommutes with the
    rear-first conversion (Ry180): applying the conversion in the
    WORLD frame mirrors the pitch in the provider frame, putting
    the crop centre tens of degrees from the subject late in the
    scene -- the identity-conversion mutant fails this gate by
    >20 deg while the zero-gyro gate's subject stays put.
    """
    from steadycut.framing.subject_coords import (
        body_attitudes, sample_attitude, world_to_body_dir,
        yaw_pitch_to_dir)
    from steadycut.framing.subject_tracker import (
        DualFisheyeVideoCrops, TrackSeed, body_to_crop_for_profile,
        stride_sample_times, track_subject)
    from steadycut.testing.synthetic_profile import AXIS, SYNTH_PROFILE

    tex = _texture()
    hz = 1000.0
    t_ = np.arange(int((DUR + 1) * hz)) / hz
    gyro = np.zeros((len(t_), 3))
    # Body pitch rate +20 deg/s about x: raw col = rate * sign.
    gyro[:, AXIS.pitch[0]] = 20.0 * AXIS.pitch[1]
    imu = Telemetry(time_s=t_, gyro=gyro,
                    accel=np.column_stack([np.full(len(t_), 9.81),
                                           np.zeros(len(t_)),
                                           np.zeros(len(t_))]),
                    model="synthetic")
    t_s, q_w = body_attitudes(imu.time_s, imu.gyro, AXIS)
    w_true = yaw_pitch_to_dir(-110.0, 0.0)
    m_pitch = body_to_crop_for_profile(SYNTH_PROFILE)
    src = tmp_path / "dual_pitch.mp4"
    frames = []
    for k in range(NFRAMES + 2):
        tt = k / FPS
        d_body = world_to_body_dir(
            w_true, sample_attitude(t_s, q_w, tt))
        frames.append(_dual_frame_dir(m_pitch @ d_body, tex))
    _write_video(src, frames, 1664, 832)
    seed = TrackSeed(t=0.0, world_yaw_deg=-110.0, world_pitch_deg=0.0,
                     size_deg=PATCH_DEG)
    with DualFisheyeVideoCrops(src, body_to_crop=m_pitch) as provider:
        times = stride_sample_times(0.0, DUR, FPS, hz=10.0)
        res = track_subject(provider, seed, t_s, q_w, times)
    errs = []
    for s in res.samples:
        got = yaw_pitch_to_dir(s.yaw_deg, s.pitch_deg)
        errs.append(float(np.degrees(np.arccos(np.clip(w_true @ got, -1, 1)))))
    assert res.stats.n_lost == 0
    assert np.median(errs) < 2.0 and max(errs) < 5.0


def test_whip_velocity_term_keeps_lock(tmp_path):
    """Synthetic whip: the velocity term is load-bearing (default suite).

    Ego yaws at 160 deg/s from t=0.5 s (the whip is established
    before the jump, so the ego gate clears). The subject's WORLD
    yaw rate jumps 8 -> 40 deg/s at t=1.0 s. Samples are a coarse
    2 Hz stride (0.5 s), amplifying the per-step displacement so
    the prediction term is decisive at the jump: hold-last
    prediction leaves the patch 20 deg (77 px) from the crop
    centre at the first fast sample, 62 px from its position in
    the previous crop. The fake tracker searches only within
    54 px (~14 deg) of its last box centre in the crop (the
    local-search behaviour the real tracker gets from its
    previous-box state), so hold-last loses lock there. With the
    rate-gated velocity term the jump sample extrapolates the
    pre-jump baseline rate (8 deg/s * 0.5 s = 4 deg), leaving a
    16 deg offset -- 47 px from the previous patch position,
    inside the search radius -- and later samples extrapolate the
    clipped 30 deg/s rate (clamped to 5 deg/step), holding lock
    with <2 deg error. Removing the velocity term (the V0 mutant)
    makes this gate fail with lost samples; the ungated variants
    are falsified by the occlusion/crossing gates. The 0.5 s
    baseline itself is NOT gated here or anywhere: a 0.05/0.1 s
    baseline passes this fixture too (smooth pre-jump rate) --
    see the `predicted_world` comment. At the real 10 Hz stride
    the same term matters through sync-offset bias during whips
    (the env-gated real T2 segment); this fixture isolates the
    prediction mechanism at a stride where it is decisive.
    """
    from steadycut.framing.subject_coords import (
        body_attitudes, yaw_pitch_to_dir)
    from steadycut.framing.subject_tracker import (
        TrackSeed, track_subject)
    from steadycut.testing.synthetic_profile import AXIS

    def ego_rate(t):
        return 160.0 if 0.5 <= t < 3.0 else 10.0

    def theta_true(t):  # analytic ego yaw (deg), u = t + 0.5 from -0.5
        u = t + 0.5
        if u < 1.0:
            return 10.0 * u
        if u < 3.5:
            return 10.0 + 160.0 * (u - 1.0)
        return 410.0 + 10.0 * (u - 3.5)

    def subj_rate(t):
        return 40.0 if t >= 1.0 else 8.0

    tt = -0.5 + np.arange(4001) / 1000.0
    rates = np.array([subj_rate(float(x)) for x in tt])
    # cumulative yaw from t=0 (tt>=0 segment), trapezoid on the 1 kHz grid
    cum = np.concatenate([[0.0], np.cumsum(
        0.5 * (rates[1:] + rates[:-1]) * np.diff(tt))])
    yaw_at0 = float(np.interp(0.0, tt, cum))

    def subj_yaw(t):
        return 20.0 + float(np.interp(t, tt, cum)) - yaw_at0

    gyro = np.zeros((len(tt), 3))
    gyro[:, AXIS.yaw[0]] = AXIS.yaw[1] * np.array(
        [ego_rate(float(x)) for x in tt])
    accel = np.column_stack([np.zeros(len(tt)), np.full(len(tt), 9.81),
                             np.zeros(len(tt))])
    imu = Telemetry(time_s=tt, gyro=gyro, accel=accel, model="synthetic")
    t_s, q_w = body_attitudes(tt, gyro, AXIS, sync_offset_ms=0.0)
    tex = cv2.resize(_texture(), (46, 46), interpolation=cv2.INTER_CUBIC)

    class WhipProvider:
        body_to_crop = np.eye(3)

        def crop(self, t, centre_yaw_body_deg, centre_pitch_body_deg,
                 crop_hw, crop_fov_deg):
            from steadycut.framing.subject_tracker import _crop_ray_grid
            rays = _crop_ray_grid(crop_hw, crop_fov_deg,
                                  centre_yaw_body_deg,
                                  centre_pitch_body_deg)
            d_w = yaw_pitch_to_dir(subj_yaw(t), SEED_PITCH)
            d_b = _rot_y(-theta_true(t)) @ d_w
            ang = np.degrees(np.arccos(np.clip(
                rays @ d_b, -1, 1)))
            iy, ix = np.unravel_index(int(np.argmin(ang)), ang.shape)
            img = np.zeros(crop_hw, np.uint8)
            h, w = tex.shape
            y0, y1 = iy - h // 2, iy - h // 2 + h
            x0, x1 = ix - w // 2, ix - w // 2 + w
            sy0, sx0 = max(0, -y0), max(0, -x0)
            dy0, dy1 = max(0, y0), min(crop_hw[0], y1)
            dx0, dx1 = max(0, x0), min(crop_hw[1], x1)
            if dy1 > dy0 and dx1 > dx0:
                img[dy0:dy1, dx0:dx1] = tex[sy0:sy0 + dy1 - dy0,
                                            sx0:sx0 + dx1 - dx0]
            return img

    class LocalSearchTracker:
        """Finds the patch only within 54 px of its last centre."""

        def init(self, crop, box):
            x, y, w, h = (float(v) for v in box)
            self._box = (w, h)
            self._centre = (x + w / 2, y + h / 2)

        def update(self, crop):
            ys, xs = np.nonzero(np.asarray(crop) > 20)
            if xs.size == 0:
                return False, (0, 0, 10, 10)
            cx, cy = float(xs.mean()), float(ys.mean())
            if np.hypot(cx - self._centre[0],
                        cy - self._centre[1]) > 54.0:
                return False, (0, 0, 10, 10)
            w, h = self._box
            self._centre = (cx, cy)
            return True, (cx - w / 2, cy - h / 2, w, h)

    seed = TrackSeed(t=0.0, world_yaw_deg=subj_yaw(0.0),
                     world_pitch_deg=SEED_PITCH, size_deg=PATCH_DEG)
    times = [round(0.5 * k, 10) for k in range(7)]
    res = track_subject(WhipProvider(), seed, t_s, q_w, times,
                        tracker_factory=LocalSearchTracker,
                        rival_match_min=None)
    assert res.stats.n_lost == 0, (
        f"whip lost lock at {[s.t for s in res.samples if s.lost][:3]}")
    errs = []
    for s in res.samples:
        gt = yaw_pitch_to_dir(subj_yaw(s.t), SEED_PITCH)
        got = yaw_pitch_to_dir(s.yaw_deg, s.pitch_deg)
        errs.append(float(np.degrees(np.arccos(np.clip(gt @ got, -1, 1)))))
    assert max(errs) < 2.0, f"whip max error {max(errs):.3f} deg"


# ------------------------------------------- falsifier: torn seam + bridge
def test_torn_meridian_patch_bridges_between_locks():
    """Synthetic seam traverse with a torn/doubled patch at the
    meridian: the tracker loses while the patch straddles the
    meridian (rendered as two copies), a same-subject re-seed after
    the traverse bounds the gap, and offline slerp bridging fills it
    with <2 deg error vs ground truth. Without bridging the same
    run reports the span lost (the pre-bridge behaviour). Static
    ego (BODY == WORLD), equator path at constant rate, so the
    great-circle chord is the true path: this gates the bridge
    plumbing and endpoint conversion, not path curvature (measured
    separately on real footage)."""
    from steadycut.framing.subject_coords import (
        body_attitudes, yaw_pitch_to_dir)
    from steadycut.framing.subject_tracker import (
        TrackSeed, bridged_spans, lost_spans, track_subject_with_reseeds)
    from steadycut.testing.synthetic_profile import AXIS

    def subj_yaw(t):
        return 80.0 + 10.0 * t

    def torn(t):
        return abs(subj_yaw(t) - 90.0) < 6.0

    tt = np.arange(0, 4001) / 1000.0
    t_s, q_w = body_attitudes(tt, np.zeros((len(tt), 3)), AXIS)
    tex = cv2.resize(_texture(), (46, 46), interpolation=cv2.INTER_CUBIC)

    class TornProvider:
        body_to_crop = np.eye(3)

        def crop(self, t, centre_yaw_body_deg, centre_pitch_body_deg,
                 crop_hw, crop_fov_deg):
            from steadycut.framing.subject_tracker import _crop_ray_grid
            rays = _crop_ray_grid(crop_hw, crop_fov_deg,
                                  centre_yaw_body_deg,
                                  centre_pitch_body_deg)
            img = np.zeros(crop_hw, np.uint8)
            h, w = tex.shape
            offsets = (-32, 32) if torn(float(t)) else (0,)
            for off in offsets:
                d_b = yaw_pitch_to_dir(subj_yaw(float(t)) + off * 0.26, 0.0)
                ang = np.degrees(np.arccos(np.clip(rays @ d_b, -1, 1)))
                iy, ix = np.unravel_index(int(np.argmin(ang)), ang.shape)
                y0, y1 = iy - h // 2, iy - h // 2 + h
                x0, x1 = ix - w // 2, ix - w // 2 + w
                sy0, sx0 = max(0, -y0), max(0, -x0)
                dy0, dy1 = max(0, y0), min(crop_hw[0], y1)
                dx0, dx1 = max(0, x0), min(crop_hw[1], x1)
                if dy1 > dy0 and dx1 > dx0:
                    img[dy0:dy1, dx0:dx1] = tex[sy0:sy0 + dy1 - dy0,
                                                sx0:sx0 + dx1 - dx0]
            return img

    class BlobTracker:
        """Succeeds on a single patch blob; fails on a doubled one
        (two separated blobs), simulating appearance collapse at the
        torn meridian. Returns the blob-centre box otherwise."""

        def init(self, crop, box):
            x, y, w, h = (float(v) for v in box)
            self._box = (w, h)
            self._centre = (x + w / 2, y + h / 2)

        def update(self, crop):
            mask = (np.asarray(crop) > 20).astype(np.uint8)
            n, _lab, stats, cent = cv2.connectedComponentsWithStats(
                mask, connectivity=8)
            blobs = [i for i in range(1, n)
                     if stats[i, cv2.CC_STAT_AREA] >= 100]
            if len(blobs) != 1:
                return False, (0, 0, 10, 10)
            cx, cy = (float(cent[blobs[0]][0]), float(cent[blobs[0]][1]))
            w, h = self._box
            self._centre = (cx, cy)
            return True, (cx - w / 2, cy - h / 2, w, h)

        def getTrackingScore(self):
            return 0.99

    seeds = [TrackSeed(t=0.0, world_yaw_deg=subj_yaw(0.0),
                       world_pitch_deg=0.0, size_deg=PATCH_DEG),
             TrackSeed(t=2.0, world_yaw_deg=subj_yaw(2.0),
                       world_pitch_deg=0.0, size_deg=PATCH_DEG)]
    times = [round(0.1 * k, 10) for k in range(31)]

    def run(bridge):
        return track_subject_with_reseeds(
            TornProvider(), seeds, t_s, q_w, times,
            bridge_max_gap_s=bridge, tracker_factory=BlobTracker,
            rival_match_min=None)

    def err(x):
        gt = yaw_pitch_to_dir(subj_yaw(x.t), 0.0)
        got = yaw_pitch_to_dir(x.yaw_deg, x.pitch_deg)
        return float(np.degrees(np.arccos(np.clip(gt @ got, -1, 1))))

    plain = run(None)
    torn_spans = lost_spans(plain.samples)
    print(f"\ntorn meridian unbridged: lost spans {torn_spans}")
    assert plain.stats.n_bridged == 0
    assert any(a < 1.4 and b > 1.6 for a, b in torn_spans)

    res = run(5.0)
    s = res.samples
    bridged = [x for x in s if x.bridged]
    errs = [err(x) for x in bridged]
    print(f"torn meridian bridged: spans {bridged_spans(s)} "
          f"n={len(bridged)} err med={np.median(errs):.3f} "
          f"max={max(errs):.3f}")
    assert res.stats.n_bridged == len(bridged) > 0
    assert tuple(bridged_spans(s)) == res.stats.bridged_spans
    assert lost_spans(s) == []
    assert max(errs) < 2.0
    assert all(x.conf == 0.5 for x in bridged)
    # Bracketing accepted samples are clean before/after the tear.
    acc = [x for x in s if not x.lost and not x.bridged]
    assert max(err(x) for x in acc) < 2.0


def _framed_patch_provider(yaw_fn, tex, present=None, torn=None,
                           tex_after=None, swap_t=None):
    """Framed (body_to_crop=I) synthetic patch provider for the coast
    falsifiers: renders `tex` (or `tex_after` from `swap_t`) at
    `yaw_fn(t)` while `present(t)`, doubled at +-8.32 deg while
    `torn(t)`. Identity attitudes make BODY == WORLD at every sample,
    so the provider-frame rim plane is yaw=90 deg."""
    from steadycut.framing.subject_coords import yaw_pitch_to_dir

    class FramedPatchProvider:
        body_to_crop = np.eye(3)

        def crop(self, t, centre_yaw_body_deg, centre_pitch_body_deg,
                 crop_hw, crop_fov_deg):
            from steadycut.framing.subject_tracker import _crop_ray_grid
            rays = _crop_ray_grid(crop_hw, crop_fov_deg,
                                  centre_yaw_body_deg,
                                  centre_pitch_body_deg)
            img = np.zeros(crop_hw, np.uint8)
            if present is not None and not present(float(t)):
                return img
            cur = tex
            if tex_after is not None and float(t) >= swap_t:
                cur = tex_after
            h, w = cur.shape
            offsets = (-32, 32) if (torn is not None
                                    and torn(float(t))) else (0,)
            for off in offsets:
                d_b = yaw_pitch_to_dir(yaw_fn(float(t)) + off * 0.26, 0.0)
                ang = np.degrees(np.arccos(np.clip(rays @ d_b, -1, 1)))
                iy, ix = np.unravel_index(int(np.argmin(ang)), ang.shape)
                y0, y1 = iy - h // 2, iy - h // 2 + h
                x0, x1 = ix - w // 2, ix - w // 2 + w
                sy0, sx0 = max(0, -y0), max(0, -x0)
                dy0, dy1 = max(0, y0), min(crop_hw[0], y1)
                dx0, dx1 = max(0, x0), min(crop_hw[1], x1)
                if dy1 > dy0 and dx1 > dx0:
                    img[dy0:dy1, dx0:dx1] = cur[sy0:sy0 + dy1 - dy0,
                                                sx0:sx0 + dx1 - dx0]
            return img

    return FramedPatchProvider()


class _BlobTracker:
    """Succeeds on a single patch blob; fails on a doubled or absent
    one. Returns the blob-centre box otherwise."""

    def init(self, crop, box):
        x, y, w, h = (float(v) for v in box)
        self._box = (w, h)
        self._centre = (x + w / 2, y + h / 2)

    def update(self, crop):
        mask = (np.asarray(crop) > 20).astype(np.uint8)
        n, _lab, stats, cent = cv2.connectedComponentsWithStats(
            mask, connectivity=8)
        blobs = [i for i in range(1, n)
                 if stats[i, cv2.CC_STAT_AREA] >= 100]
        if len(blobs) != 1:
            return False, (0, 0, 10, 10)
        cx, cy = (float(cent[blobs[0]][0]), float(cent[blobs[0]][1]))
        w, h = self._box
        self._centre = (cx, cy)
        return True, (cx - w / 2, cy - h / 2, w, h)

    def getTrackingScore(self):
        return 0.99


class _LatchedBlobTracker:
    """Local-search blob tracker with carried centre state: succeeds
    only on exactly one blob within 45 px of its centre and within
    25 px. On an ambiguous (doubled) crop it fails and latches its
    centre onto the nearest blob -- the carried-template poisoning
    the per-step frozen re-init in the coast path exists to discard.
    Without the re-init the latched centre stays on the last tear
    copy and the single patch as it moves away never re-enters the
    25 px window; with the re-init each coast step searches from the
    frozen centre again and relocks."""

    def init(self, crop, box):
        x, y, w, h = (float(v) for v in box)
        self._box = (w, h)
        self._centre = (x + w / 2, y + h / 2)

    def update(self, crop):
        mask = (np.asarray(crop) > 20).astype(np.uint8)
        n, _lab, stats, cent = cv2.connectedComponentsWithStats(
            mask, connectivity=8)
        blobs = [(float(cent[i][0]), float(cent[i][1]))
                 for i in range(1, n)
                 if stats[i, cv2.CC_STAT_AREA] >= 100]
        cx, cy = self._centre
        near = [b for b in blobs
                if np.hypot(b[0] - cx, b[1] - cy) <= 45.0]
        w, h = self._box

        def box_at(b):
            return (b[0] - w / 2, b[1] - h / 2, w, h)

        if len(near) == 1 and np.hypot(near[0][0] - cx,
                                       near[0][1] - cy) <= 25.0:
            self._centre = near[0]
            return True, box_at(near[0])
        if len(near) >= 2:
            # Ambiguous: latch onto the nearest blob (first in raster
            # order wins ties) and fail, as a carried update latching
            # onto one tear copy would.
            self._centre = min(near,
                               key=lambda b: np.hypot(b[0] - cx,
                                                      b[1] - cy))
        return False, box_at(self._centre)

    def getTrackingScore(self):
        return 0.99


def _identity_attitudes():
    from steadycut.framing.subject_coords import body_attitudes
    from steadycut.testing.synthetic_profile import AXIS
    tt = np.arange(0, 4001) / 1000.0
    return body_attitudes(tt, np.zeros((len(tt), 3)), AXIS)


def test_framed_off_meridian_disappearance_does_not_coast():
    """Coast entry is meridian-gated, not merely frame-gated: a
    framed provider whose subject vanishes far from the meridian
    (yaw 0-30 deg, rim-plane distance >= 60 deg) must go lost and
    stay lost even when the patch later returns -- no coast episode
    opens, so there is nothing to relock. Mutating the straddle
    predicate to always-True would coast through the gap and relock
    on the returned patch, failing this test."""
    from steadycut.framing.subject_tracker import (
        TrackSeed, coasted_spans, track_subject)
    tex = cv2.resize(_texture(), (46, 46), interpolation=cv2.INTER_CUBIC)

    def yaw_fn(t):
        return 10.0 * t

    prov = _framed_patch_provider(
        yaw_fn, tex, present=lambda t: t < 1.0 or t >= 2.0)
    seed = TrackSeed(t=0.0, world_yaw_deg=yaw_fn(0.0),
                     world_pitch_deg=0.0, size_deg=PATCH_DEG)
    times = [round(0.1 * k, 10) for k in range(31)]
    res = track_subject(prov, seed, *_identity_attitudes(), times,
                        tracker_factory=_BlobTracker,
                        rival_match_min=None, coast_max_s=5.0)
    s = res.samples
    first_lost = next((x.t for x in s if x.lost), None)
    print(f"\noff-meridian vanish: first lost {first_lost} "
          f"n_coasted={res.stats.n_coasted}")
    assert first_lost is not None and 0.95 <= first_lost <= 1.15
    assert res.stats.n_coasted == 0
    assert coasted_spans(s) == []
    assert all(x.lost for x in s if x.t >= first_lost)


def test_at_meridian_disappearance_expires_to_lost():
    """A framed disappearance AT the meridian opens a coast episode,
    but if the patch never returns within the cap the episode
    expires: provisional coasted samples convert to lost and a
    later patch return does not resurrect the track. Dropping the
    expiry conversion would leave coasted samples (and a relock on
    the returned patch), failing this test."""
    from steadycut.framing.subject_tracker import (
        TrackSeed, coasted_spans, lost_spans, track_subject)
    tex = cv2.resize(_texture(), (46, 46), interpolation=cv2.INTER_CUBIC)

    def yaw_fn(t):
        return 80.0 + 10.0 * t

    prov = _framed_patch_provider(
        yaw_fn, tex, present=lambda t: t < 0.9 or t >= 2.0)
    seed = TrackSeed(t=0.0, world_yaw_deg=yaw_fn(0.0),
                     world_pitch_deg=0.0, size_deg=PATCH_DEG)
    times = [round(0.1 * k, 10) for k in range(31)]
    res = track_subject(prov, seed, *_identity_attitudes(), times,
                        tracker_factory=_BlobTracker,
                        rival_match_min=None, coast_max_s=0.5)
    s = res.samples
    print(f"\nat-meridian vanish (cap 0.5): lost spans "
          f"{lost_spans(s)} n_coasted={res.stats.n_coasted}")
    assert res.stats.n_coasted == 0
    assert coasted_spans(s) == []
    # Episode opened at the meridian (failure at 0.9 s) and expired;
    # everything from the failure on is lost, including the return.
    assert lost_spans(s) and lost_spans(s)[0][0] <= 1.0
    assert all(x.lost for x in s if x.t >= 0.9)


def test_coast_refuses_drifted_last_accepted_patch():
    """The frozen coast reference must be the trusted anchor, not
    the last accepted patch: after a one-step appearance swap the
    tracker happily follows the new texture (one-step NCC ~0 clears
    the -0.15 deep-collapse bound), but that patch never agrees
    with the anchor, so the trusted anchor stays on the original
    texture and coast entry at the meridian tear is refused -- the
    track goes lost instead of coasting and relocking on the
    swapped-in patch. This pins the entry agreement check, not
    which patch is frozen: freezing the last accepted patch
    instead, with the entry checks kept, also refuses entry here
    (the two are equivalent once entry requires agreement with
    the anchor) and passes this test -- only removing the entry
    conditions lets the swapped-in patch coast and relock."""
    from steadycut.framing.subject_tracker import (
        TrackSeed, coasted_spans, track_subject)
    tex = cv2.resize(_texture(), (46, 46), interpolation=cv2.INTER_CUBIC)
    rng = np.random.default_rng(99)
    other = rng.integers(40, 256, (14, 14)).astype(np.uint8)
    other = cv2.GaussianBlur(
        cv2.resize(other, (68, 68), interpolation=cv2.INTER_CUBIC),
        (3, 3), 0)
    tex_after = cv2.resize(other, (46, 46), interpolation=cv2.INTER_CUBIC)

    def yaw_fn(t):
        return 70.0 + 10.0 * t

    prov = _framed_patch_provider(
        yaw_fn, tex, torn=lambda t: abs(yaw_fn(t) - 90.0) < 6.0,
        tex_after=tex_after, swap_t=0.5)
    seed = TrackSeed(t=0.0, world_yaw_deg=yaw_fn(0.0),
                     world_pitch_deg=0.0, size_deg=PATCH_DEG)
    times = [round(0.1 * k, 10) for k in range(31)]
    res = track_subject(prov, seed, *_identity_attitudes(), times,
                        tracker_factory=_BlobTracker,
                        rival_match_min=None, coast_max_s=5.0)
    s = res.samples
    first_lost = next((x.t for x in s if x.lost), None)
    print(f"\nswap drift then tear: first lost {first_lost} "
          f"n_coasted={res.stats.n_coasted}")
    assert first_lost is not None and 1.45 <= first_lost <= 1.65
    assert res.stats.n_coasted == 0
    assert coasted_spans(s) == []
    assert all(x.lost for x in s if x.t >= first_lost)


def test_coast_frozen_reinit_each_step_relocks():
    """Each coast step must re-detect by one-shot re-init from the
    frozen trusted crop/box: with a local-search tracker whose
    carried centre latches onto a tear copy during the doubled
    samples, only the per-step re-init (searching from the frozen
    centre again) relocks after the narrow tear (relock measured
    sample at 1.4 s). Removing the re-init leaves the centre
    latched on the last tear copy, the returning patch never
    re-enters the search window, and the episode expires to lost --
    failing this test."""
    from steadycut.framing.subject_coords import yaw_pitch_to_dir
    from steadycut.framing.subject_tracker import (
        TrackSeed, coasted_spans, lost_spans, track_subject)
    tex = cv2.resize(_texture(), (46, 46), interpolation=cv2.INTER_CUBIC)

    def yaw_fn(t):
        return 80.0 + 10.0 * t

    prov = _framed_patch_provider(
        yaw_fn, tex, torn=lambda t: abs(yaw_fn(t) - 90.0) < 2.0)
    seed = TrackSeed(t=0.0, world_yaw_deg=yaw_fn(0.0),
                     world_pitch_deg=0.0, size_deg=PATCH_DEG)
    times = [round(0.1 * k, 10) for k in range(31)]

    def err(x):
        gt = yaw_pitch_to_dir(yaw_fn(x.t), 0.0)
        got = yaw_pitch_to_dir(x.yaw_deg, x.pitch_deg)
        return float(np.degrees(np.arccos(np.clip(gt @ got, -1, 1))))

    res = track_subject(prov, seed, *_identity_attitudes(), times,
                        tracker_factory=_LatchedBlobTracker,
                        rival_match_min=None, coast_max_s=5.0)
    s = res.samples
    spans = coasted_spans(s)
    print(f"\nlatched-tracker narrow tear: coasted spans {spans} "
          f"n_lost={res.stats.n_lost}")
    assert lost_spans(s) == []
    assert res.stats.n_coasted > 0
    assert spans and abs(spans[0][0] - 0.9) < 1e-9
    assert spans[0][1] <= 1.3 + 1e-9
    relock = [x for x in s if x.t > spans[0][1]
              and not x.lost and not x.coasted]
    assert relock and abs(relock[0].t - 1.4) < 1e-9
    measured = [x for x in s if not x.lost and not x.coasted]
    assert max(err(x) for x in measured) < 2.0
    assert all(not x.lost and not x.coasted for x in s if x.t >= 1.4)


def test_torn_meridian_coast_relocks_after_crossing():
    """Coast through the torn meridian: same synthetic traverse as
    the bridge gate, single seed, no re-seed. While the patch is
    doubled the tracker fails ON the meridian, so samples coast at
    the predicted (held) direction with the frozen template; once
    the patch is single again the one-shot re-detection passes
    `COAST_CONFIRM_STEPS` times and the track relocks on the true
    subject with no lost samples. With a cap shorter than the tear
    the episode expires instead: provisional coasted samples convert
    to lost and nothing is resurrected."""
    from steadycut.framing.subject_coords import (
        body_attitudes, yaw_pitch_to_dir)
    from steadycut.framing.subject_tracker import (
        COAST_CONF, TrackSeed, coasted_spans, lost_spans, track_subject)
    from steadycut.testing.synthetic_profile import AXIS

    def subj_yaw(t):
        return 80.0 + 10.0 * t

    def torn(t):
        return abs(subj_yaw(t) - 90.0) < 6.0

    tt = np.arange(0, 4001) / 1000.0
    t_s, q_w = body_attitudes(tt, np.zeros((len(tt), 3)), AXIS)
    tex = cv2.resize(_texture(), (46, 46), interpolation=cv2.INTER_CUBIC)

    class TornProvider:
        body_to_crop = np.eye(3)

        def crop(self, t, centre_yaw_body_deg, centre_pitch_body_deg,
                 crop_hw, crop_fov_deg):
            from steadycut.framing.subject_tracker import _crop_ray_grid
            rays = _crop_ray_grid(crop_hw, crop_fov_deg,
                                  centre_yaw_body_deg,
                                  centre_pitch_body_deg)
            img = np.zeros(crop_hw, np.uint8)
            h, w = tex.shape
            offsets = (-32, 32) if torn(float(t)) else (0,)
            for off in offsets:
                d_b = yaw_pitch_to_dir(subj_yaw(float(t)) + off * 0.26, 0.0)
                ang = np.degrees(np.arccos(np.clip(rays @ d_b, -1, 1)))
                iy, ix = np.unravel_index(int(np.argmin(ang)), ang.shape)
                y0, y1 = iy - h // 2, iy - h // 2 + h
                x0, x1 = ix - w // 2, ix - w // 2 + w
                sy0, sx0 = max(0, -y0), max(0, -x0)
                dy0, dy1 = max(0, y0), min(crop_hw[0], y1)
                dx0, dx1 = max(0, x0), min(crop_hw[1], x1)
                if dy1 > dy0 and dx1 > dx0:
                    img[dy0:dy1, dx0:dx1] = tex[sy0:sy0 + dy1 - dy0,
                                                sx0:sx0 + dx1 - dx0]
            return img

    class BlobTracker:
        """Succeeds on a single patch blob; fails on a doubled one
        (two separated blobs), simulating appearance collapse at the
        torn meridian. Returns the blob-centre box otherwise."""

        def init(self, crop, box):
            x, y, w, h = (float(v) for v in box)
            self._box = (w, h)
            self._centre = (x + w / 2, y + h / 2)

        def update(self, crop):
            mask = (np.asarray(crop) > 20).astype(np.uint8)
            n, _lab, stats, cent = cv2.connectedComponentsWithStats(
                mask, connectivity=8)
            blobs = [i for i in range(1, n)
                     if stats[i, cv2.CC_STAT_AREA] >= 100]
            if len(blobs) != 1:
                return False, (0, 0, 10, 10)
            cx, cy = (float(cent[blobs[0]][0]), float(cent[blobs[0]][1]))
            w, h = self._box
            self._centre = (cx, cy)
            return True, (cx - w / 2, cy - h / 2, w, h)

        def getTrackingScore(self):
            return 0.99

    seed = TrackSeed(t=0.0, world_yaw_deg=subj_yaw(0.0),
                     world_pitch_deg=0.0, size_deg=PATCH_DEG)
    times = [round(0.1 * k, 10) for k in range(31)]

    def err(x):
        gt = yaw_pitch_to_dir(subj_yaw(x.t), 0.0)
        got = yaw_pitch_to_dir(x.yaw_deg, x.pitch_deg)
        return float(np.degrees(np.arccos(np.clip(gt @ got, -1, 1))))

    res = track_subject(TornProvider(), seed, t_s, q_w, times,
                        tracker_factory=BlobTracker, rival_match_min=None,
                        coast_max_s=5.0)
    coasted = [x for x in res.samples if x.coasted]
    errs = [err(x) for x in coasted]
    measured_errs = [err(x) for x in res.samples
                     if not x.lost and not x.coasted]
    print(f"\ntorn coast: spans {coasted_spans(res.samples)} "
          f"n={len(coasted)} err p95={np.percentile(errs, 95):.2f} "
          f"measured max err={max(measured_errs):.3f}")
    # Relocked after the tear with no lost samples anywhere.
    assert lost_spans(res.samples) == []
    assert res.stats.n_coasted == len(coasted) > 0
    assert tuple(coasted_spans(res.samples)) == res.stats.coasted_spans
    assert all(x.conf == COAST_CONF for x in coasted)
    # Coasted span covers the tear and ends by relock (~1.9 s);
    # measured samples (incl. post-relock) stay on ground truth.
    assert coasted_spans(res.samples)[0][0] < 1.0
    assert coasted_spans(res.samples)[0][1] < 2.5
    assert max(measured_errs) < 2.0
    # Held prediction during a 1.1 s tear at 10 deg/s: error grows
    # linearly to ~11 deg; reported, not hidden (p95 bound here).
    assert np.percentile(errs, 95) < 15.0
    after = [x for x in res.samples if x.t >= 2.0]
    assert after and all(not x.lost and not x.coasted for x in after)

    # Cap below the tear width: re-detection never confirms in time,
    # so the provisional episode converts to lost (no resurrection).
    short = track_subject(TornProvider(), seed, t_s, q_w, times,
                          tracker_factory=BlobTracker,
                          rival_match_min=None, coast_max_s=0.5)
    print(f"\ntorn coast cap 0.5: lost spans {lost_spans(short.samples)} "
          f"n_coasted={short.stats.n_coasted}")
    assert short.stats.n_coasted == 0
    assert coasted_spans(short.samples) == []
    assert lost_spans(short.samples)
    assert all(x.lost for x in short.samples if x.t > 1.0)


def test_occlusion_with_coast_enabled_stays_lost(sphere_scene, nano_weights):
    """Coast must not resurrect an occlusion: the equirect provider
    names no frame (no torn meridian to straddle), so even with
    `coast_max_s` passed no coast episode opens and the occluder run
    stays lost exactly as without coasting."""
    from steadycut.framing.subject_tracker import (
        EquirectVideoCrops, TrackSeed, coasted_spans, stride_sample_times,
        track_subject)
    _src, occ_src, imu, _tex = sphere_scene
    t_s, q_w = _attitudes(imu)
    seed = TrackSeed(t=0.0, world_yaw_deg=_subject_world_yaw(0.0),
                     world_pitch_deg=SEED_PITCH, size_deg=PATCH_DEG)
    with EquirectVideoCrops(occ_src) as provider:
        assert getattr(provider, "body_to_crop", None) is None
        times = stride_sample_times(0.0, DUR, FPS, hz=10.0)
        res = track_subject(provider, seed, t_s, q_w, times,
                            coast_max_s=5.0)
    s = res.samples
    first_lost = next(x.t for x in s if x.lost)
    print(f"\nocclusion+coast: first lost t={first_lost:.2f} "
          f"n_coasted={res.stats.n_coasted} n_lost={res.stats.n_lost}")
    assert res.stats.n_coasted == 0
    assert coasted_spans(s) == []
    assert first_lost <= OCC[0] + 0.15
    assert all(x.lost for x in s if x.t > first_lost)


# ---------------------------------------------------------- real footage (b)
REAL_LRV = os.environ.get("STEADYCUT_T2_REAL_LRV", "")
REAL_INSV = os.environ.get("STEADYCUT_T2_REAL_INSV", "")
REAL_LABELS = os.environ.get(
    "STEADYCUT_T2_LABELS",
    str(REPO / "experiments" / "subject_tracking_labels.json"))


@pytest.mark.skipif(not REAL_LRV,
                    reason="real LRV segment is env-gated: set "
                           "STEADYCUT_T2_REAL_LRV (+STEADYCUT_T2_REAL_INSV) "
                           "for the label drift check")
def test_real_lrv_segment_vs_t0_labels(nano_weights, tmp_path):
    from steadycut.framing.subject_coords import (
        body_attitudes, body_dir_to_world_dir, sample_attitude,
        yaw_pitch_to_dir)
    from steadycut.framing.subject_tracker import (
        DualFisheyeVideoCrops, TrackSeed, body_to_crop_for_profile,
        lens_pixel_body_dir, track_subject)
    from steadycut.ingest.cameras.factory import fit_lens_circle
    from steadycut.ingest.telemetry import read_telemetry
    from steadycut.ingest.cameras import registry
    lrv, insv = Path(REAL_LRV), Path(REAL_INSV)
    if not (lrv.exists() and insv.exists()):
        pytest.skip(f"real media missing: {lrv} / {insv}")
    if not Path(REAL_LABELS).exists():
        pytest.skip(f"labels missing: {REAL_LABELS}")
    labels = [l for l in json.loads(Path(REAL_LABELS).read_text())
              if l.get("visible") and l.get("href")]
    labels = sorted(labels, key=lambda l: l["frame"])
    # First continuous segment only (bench split at the t=65 gap).
    seg = [labels[0]]
    for lab in labels[1:]:
        if lab["frame"] - seg[-1]["frame"] > 45:
            break
        seg.append(lab)
    ident = registry.identify(str(insv))
    profile = ident.get("profile")
    if profile is None or getattr(profile, "axis_map", None) is None:
        pytest.skip(f"no measured axis map for {insv}: {ident.get('status')}")
    imu = read_telemetry(str(insv), profile=profile)
    cap = cv2.VideoCapture(str(lrv))
    ok, frame0 = cap.read()
    fps_cap = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    if not ok:
        pytest.skip(f"cannot decode first LRV frame: {lrv}")
    hw = frame0.shape[1] // 2
    fit = fit_lens_circle(frame0[:, :hw])
    circle = (fit["cx"], fit["cy"], fit["r"])
    half_fov = 91.065                     # makernotes front-lens value
    fps = fps_cap or 29.97                # label frames are source frames
    # Producer == render sync: derive the offset exactly as the CLI
    # does (measure_sync on this window; -lag when |r| clears the
    # estimator threshold, else 0) and build attitudes with it for
    # BOTH the label conversion and the tracker -- no fitted constant.
    # The measured offset for this file is build-dependent: +10 ms
    # under the repo venv OpenCV (lag -10, r -0.595) and +20 ms
    # under the system OpenCV build (lag -20, r -0.425); far_track
    # is seeded, so the difference is the build, not RNG state.
    # At that offset the gate holds lock (max centre step 5.2 deg,
    # min patch NCC +0.114) because body_attitudes applies the
    # AxisMap signs: without them the integrated attitude is the
    # inverse path, whose crop-prediction error through the ego whip
    # (~2x ego rotation per 100 ms sample) slides the box off the subject
    # until patch NCC collapses (-0.237 at the loss, t=43.38 s). Every
    # estimator variant (pitch, yaw, differenced, high-passed) peaks
    # at the same lag.
    from steadycut.core.pipeline import ClipSpec, measure_sync
    seg_start = seg[0]["frame"] / fps
    seg_dur = (seg[-1]["frame"] - seg[0]["frame"]) / fps
    sync = measure_sync(ClipSpec(source=str(insv), start=seg_start,
                                 duration=seg_dur, profile=profile),
                        workdir=tmp_path / "sync", track_stride=1)
    sync_offset_ms = (0.0 if abs(sync.r_best) < sync.r_thresh
                      else -float(sync.lag_ms))
    print(f"\nreal LRV sync: lag {sync.lag_ms:+.0f} ms r {sync.r_best:+.3f} "
          f"(thresh {sync.r_thresh:.3f}) -> offset {sync_offset_ms:+.0f} ms")
    t_s, q_w = body_attitudes(imu.time_s, imu.gyro, profile.axis_map,
                              sync_offset_ms=sync_offset_ms)
    seed_lab = seg[0]
    t_seed = seed_lab["frame"] / fps
    m_b2c = body_to_crop_for_profile(profile)
    d_body = lens_pixel_body_dir(seed_lab["href"][0], seed_lab["href"][1],
                                 circle, half_fov, body_to_crop=m_b2c)
    d_world = body_dir_to_world_dir(
        d_body, sample_attitude(t_s, q_w, t_seed))
    from steadycut.framing.subject_coords import dir_to_yaw_pitch
    sy, sp = dir_to_yaw_pitch(d_world)
    f_eq = circle[2] / np.radians(half_fov)
    side_px = 1.15 * np.sqrt(seed_lab["helmet_area"])
    size_deg = float(np.degrees(2 * np.arctan((side_px / 2) / f_eq)))
    seed = TrackSeed(t=t_seed, world_yaw_deg=float(sy),
                     world_pitch_deg=float(sp), size_deg=size_deg)
    stride = max(1, int(round(fps / 10.0)))
    times = [f / fps for f in range(seed_lab["frame"],
                                    seg[-1]["frame"] + 1, stride)]
    with DualFisheyeVideoCrops(lrv, body_to_crop=m_b2c) as provider:
        # Provider stamps frame i at i/fps; align its fps to the labels'.
        provider.fps = fps
        res = track_subject(provider, seed, t_s, q_w, times)
    assert res.stats.n_lost == 0, (
        f"real segment lost lock at "
        f"{[s.t for s in res.samples if s.lost][:3]}")
    by_time = [(s.t, s) for s in res.samples]
    errs = []
    for lab in seg:
        t_lab = lab["frame"] / fps
        _t, s = min(by_time, key=lambda ts: abs(ts[0] - t_lab))
        if abs(s.t - t_lab) > 1.5 / fps:
            continue
        d_lab_b = lens_pixel_body_dir(lab["href"][0], lab["href"][1],
                                      circle, half_fov, body_to_crop=m_b2c)
        d_lab_w = body_dir_to_world_dir(
            d_lab_b, sample_attitude(t_s, q_w, t_lab))
        d_trk = yaw_pitch_to_dir(s.yaw_deg, s.pitch_deg)
        errs.append(float(np.degrees(np.arccos(
            np.clip(float(d_lab_w @ d_trk), -1, 1)))))
    errs = np.asarray(errs)
    print(f"\nreal LRV: n={len(errs)} median {np.median(errs):.3f} deg "
          f"max {errs.max():.3f}; ms/sample med "
          f"{res.stats.sample_ms_median:.1f} p90 "
          f"{res.stats.sample_ms_p90:.1f}; wall ratio "
          f"{res.stats.wall_ratio:.3f}x (span-only "
          f"{res.stats.span_wall_ratio:.3f}x, seed "
          f"{res.stats.seed_ms:.0f} ms incl prefix "
          f"{res.stats.prefix_s:.2f}s media / "
          f"{res.stats.seed_prefix_ms:.0f} ms)")
    # Label-error gate class: raw median 0.80 deg, LF < 2 deg.
    assert np.median(errs) < 2.0


# ------------------------------------------- real footage (c): X4 ski seam
FILE006_LRV = os.environ.get("STEADYCUT_FILE006_LRV", "")
FILE006_INSV = os.environ.get("STEADYCUT_FILE006_INSV", "")


@pytest.mark.skipif(not (FILE006_LRV and FILE006_INSV),
                    reason="X4 ski seam gate is env-gated: set "
                           "STEADYCUT_FILE006_LRV + STEADYCUT_FILE006_INSV")
def test_real_file006_seam_gap_refused_by_bridge_cap(nano_weights):
    """Real X4 ski file006 (right lens): seed 480 locks then
    loses through the seam traverse, never relocking single-seed.
    A same-subject re-seed at 540 bounds the gap far wider than any
    defensible straight-chord cap -- so bridging at an explicit
    test cap (5 s, chosen for this gate only; there is no derived
    default cap) must refuse it (no bridged samples, seam span stays
    lost), while the 540 segment still locks.

    The lock-end time is build-dependent (measured 515.55 s under
    the repo venv -- telemetry-parser 0.3 -- and 527.46 s under the
    system build at this tip; OpenCV is 5.1.0 on both, and the
    divergence traces to telemetry-parser 0.4.0 outside the
    pyproject <0.4 pin: its gyro columns come back cyclically
    permuted -- system columns equal venv columns (1, 2, 0), max
    diff 0.0 over 614,176 samples -- rotating every attitude-derived
    direction), so this gate asserts the invariant,
    not either build's lock time: the seam lost span starts in
    [513, 530] s, its bracket (last accepted before the span to
    first accepted after it) is wider than the cap, nothing is
    bridged, and the 540 re-seed locks. This invariant does not
    validate the attitude itself: the system build's 527.46 s lock
    end was measured on the permuted attitude above, so passing
    here under the system build is not evidence either build's
    directions agree -- the coast gate below refuses to run under
    telemetry-parser >= 0.4 for exactly that reason. Context (one-off
    measurements against a 30 Hz reference track, not gated by
    this test): straight-slerp
    residuals over that bracket vs the 30 Hz reference track are
    median ~84 deg, and even 0.5 s slerp brackets elsewhere on this
    footage carry median 1.55 / p95 7.4 deg residuals, so no cap is
    claimed 1-2 deg on real footage; the <2 deg gates are synthetic
    (the torn-meridian fixture and the pitched great-circle bridge
    unit). Note the refusal is labelling only: the render aim still
    interpolates yaw/pitch between the bracketing accepted anchors
    across this refused span (see `_subject_aimed`). Seed
    pixels and the +60 ms sync offset are the measured file006
    values (subject px at t=480 in the right lens; re-seed px at
    t=540)."""
    import math as _math

    from steadycut.framing.subject_coords import (
        body_attitudes, body_dir_to_world_dir, dir_to_yaw_pitch,
        sample_attitude)
    from steadycut.framing.subject_tracker import (
        DualFisheyeVideoCrops, TrackSeed, body_to_crop_for_profile,
        bridged_spans, lost_spans, stride_sample_times,
        track_subject_with_reseeds)
    from steadycut.ingest.cameras.factory import fit_lens_circle
    from steadycut.ingest.telemetry import read_telemetry
    from steadycut.ingest.cameras import registry

    ident = registry.identify(FILE006_INSV)
    profile = ident.get("profile")
    assert profile is not None
    imu = read_telemetry(FILE006_INSV, profile=profile)
    cap = cv2.VideoCapture(FILE006_LRV)
    ok, frame0 = cap.read()
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 29.97
    cap.release()
    assert ok
    hw = frame0.shape[1] // 2
    fit_r = fit_lens_circle(frame0[:, hw:])
    cx, cy, r = fit_r["cx"], fit_r["cy"], fit_r["r"]
    half_r = 90.300
    m = body_to_crop_for_profile(profile)
    t_s, q_w = body_attitudes(imu.time_s, imu.gyro, profile.axis_map,
                              sync_offset_ms=60.0)

    def seed_from_px(t, px, py):
        ox, oy = float(px) - cx, float(py) - cy
        rho = max(float(np.hypot(ox, oy)), 1e-9)
        inc = rho / r * _math.radians(half_r)
        s = _math.sin(inc) / rho
        d_prov = np.array([-ox * s, -oy * s, -_math.cos(inc)])
        d_world = body_dir_to_world_dir(m.T @ d_prov,
                                        sample_attitude(t_s, q_w, t))
        sy, sp = dir_to_yaw_pitch(d_world)
        return TrackSeed(t=float(t), world_yaw_deg=float(sy),
                         world_pitch_deg=float(sp), size_deg=20.0)

    seeds = [seed_from_px(480.0, 112.0, 453.0),
             seed_from_px(540.0, 503.0, 662.0)]
    times = stride_sample_times(480.0, 570.0, fps, hz=10.0)
    cap_s = 5.0  # explicit test cap only; no derived default exists
    with DualFisheyeVideoCrops(FILE006_LRV, t0=0.0, body_to_crop=m) as prov:
        prov.fps = fps
        res = track_subject_with_reseeds(
            prov, seeds, t_s, q_w, times, bridge_max_gap_s=cap_s)
    spans = lost_spans(res.samples)
    print(f"\nX4 ski file006 reseeded+bridge{cap_s:g}s: lost spans {spans}, "
          f"n_bridged={res.stats.n_bridged}, "
          f"bridged spans {bridged_spans(res.samples)}")
    # Invariant (not build lock-time): the seam bracket is wider
    # than the cap, so nothing bridges; the 540 re-seed locks.
    # Lock end is build-dependent (515.55 s with telemetry-parser
    # 0.3 / 527.46 s with 0.4.0, whose gyro axes are permuted;
    # OpenCV 5.1.0 on both builds measured), hence the wide
    # span-start window.
    assert res.stats.n_bridged == 0
    assert bridged_spans(res.samples) == []
    seam = [sp for sp in spans if 513.0 <= sp[0] <= 530.0]
    assert seam, spans
    a, b = seam[0]
    left = [x for x in res.samples if not x.lost and x.t < a]
    right = [x for x in res.samples if not x.lost and x.t > b]
    assert left and right, spans
    bracket_s = right[0].t - left[-1].t
    print(f"X4 ski file006 seam bracket {bracket_s:.2f} s "
          f"({left[-1].t:.2f}..{right[0].t:.2f}), cap {cap_s:g} s")
    assert bracket_s > cap_s
    assert b >= 539.0, seam
    # The 540 re-seed locks (samples just after it accepted).
    assert any(not x.lost for x in res.samples if 540.0 <= x.t < 545.0)


@pytest.mark.skipif(not (FILE006_LRV and FILE006_INSV),
                    reason="X4 ski coast gate is env-gated: set "
                           "STEADYCUT_FILE006_LRV + STEADYCUT_FILE006_INSV")
def test_real_file006_coast_refuses_drifted_seam_lock(nano_weights):
    """Real file006 coast gate: single seed at 480 with
    `coast_max_s=3.0`, the track must REFUSE to coast at the stitch
    seam and go lost there -- the honest outcome on this footage.

    Why refusal is correct here (measured on pixels): crops
    centred on each accepted sample's own direction show the
    tracker on the orange-helmet child through 512.45 s, then
    intermittent off-subject excursions -- seam/sky at
    512.55-513.25 s, back on an orange-helmet child at
    513.35-513.65 s, seam edge at 513.75-514.85 s, and on an
    orange-helmet child again at 514.95-515.45 s -- all accepted
    (this predates coasting; base accepts the same samples and
    then loses lock at 515.55 s). Several look-alike children are
    in frame, so identity cannot be verified past 512.45 s. The
    pre-fix tip froze the last accepted patch at 515.45 s (on an
    orange-helmet child, per those pixels), coasted, and its
    relock samples at 515.85-529.06 s sat on empty snow beside
    the seam, reporting ~13 s of measured lock on the wrong
    target.
    The trusted anchor breaks the chain at 512.55 s: anchor
    agreement stays below COAST_TRUST_MIN, the anchor last advances
    at 512.45 s, and at the 515.55 s failure it is 3.10 s old
    (healthy anchor gaps on this segment are <= 0.30 s) with
    last-patch agreement 0.577 < 0.6. Coast entry is therefore
    refused and the track stays lost, exactly as base. Accepted
    samples after 512.45 s are NOT claimed on-subject by this
    gate; identity cannot be verified past 512.45 s. (The
    `conf == COAST_CONF` check over coasted samples below is
    vacuous while `n_coasted == 0` -- report-only here.)

    Pixel/label evidence (orange-helmet HSV blob, largest component
    in the rendered crop): the subject is in frame and being
    followed pre-drift (area 125 px at 510.04 s, 176 px at
    512.04 s, asserted >= 80 px), and is absent from the held
    (lost) crops after the refusal (<= 8 px at 515.85/518.55/
    520.55 s, asserted < 20 px) -- the held centre sits off-subject,
    so any relock there would be on snow/seam, which the refusal
    prevents. The 30 Hz reference (seed 480, coast off) locks to
    512.91 s; over the pre-drift accepted overlap (<= 512.35 s) the
    two tracks must agree to < 5 deg p95 -- a real bound on a
    non-empty overlap, replacing the previous vacuous assertion
    over the (then empty) coasted overlap, which is now reported
    only: with no coasted samples its overlap is empty by
    construction and any bound on it would be vacuous. The B540
    reference is not run: the track ends at 515.45 s, structurally
    before the 540 s window.

    Cap basis: `coast_max_s=3.0` here is a test cap, not a derived
    default (the library default stays off). It exceeds 3x the
    longest coast episode measured on the pre-fix tip (0.9 s span
    at 527.96 s, 1.0 s entry-to-relock), so expiry cannot mask a
    relock; on this footage the refusal is at entry, so the
    outcome does not depend on the cap value. Entry-only meridian
    gating (continuation documented in `track_subject`): the
    pre-fix tip's later spans also stayed within the crop
    half-diagonal at entry, on every coasted step and at relock
    (crop-plane distances 8.4->24.5->36.7 deg and 29.0->26.5->
    27.8 deg against a 39.2 deg half-diagonal), and are
    unreachable because the first episode is refused.

    Build note: this gate SKIPS under telemetry-parser >= 0.4
    (outside the pyproject <0.4 pin): 0.4.0 returns gyro columns
    cyclically permuted (system columns equal venv columns
    (1, 2, 0), max diff 0.0 over 614,176 samples; OpenCV is 5.1.0
    on both builds), rotating every attitude-derived direction, so
    the coast gate fails there (n_coasted=0 on a wrong attitude)
    and must not be read as passing. Seed pixels and the +60 ms
    sync offset are the measured file006 values (subject px at
    t=480 in the right lens)."""
    import importlib.metadata as _md
    import math as _math

    _tp = _md.version("telemetry-parser")
    if tuple(int(p) for p in _tp.split(".")[:2]) >= (0, 4):
        pytest.skip(
            f"X4 ski file006 coast gate needs telemetry-parser <0.4 (the "
            f"pyproject pin), got {_tp}: 0.4.0 returns gyro axes "
            f"cyclically permuted (system columns = venv columns "
            f"(1, 2, 0), max diff 0.0 over 614176 samples), so every "
            f"attitude-derived direction is rotated and this gate "
            f"fails there by construction")

    from steadycut.framing.subject_coords import (
        body_attitudes, body_dir_to_world_dir, dir_to_yaw_pitch,
        sample_attitude, yaw_pitch_to_dir)
    from steadycut.framing.subject_tracker import (
        COAST_CONF, DualFisheyeVideoCrops, TrackSeed,
        body_to_crop_for_profile, coasted_spans, stride_sample_times,
        track_subject)
    from steadycut.ingest.cameras.factory import fit_lens_circle
    from steadycut.ingest.telemetry import read_telemetry
    from steadycut.ingest.cameras import registry

    ident = registry.identify(FILE006_INSV)
    profile = ident.get("profile")
    assert profile is not None
    imu = read_telemetry(FILE006_INSV, profile=profile)
    cap = cv2.VideoCapture(FILE006_LRV)
    ok, frame0 = cap.read()
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 29.97
    cap.release()
    assert ok
    hw = frame0.shape[1] // 2
    fit_r = fit_lens_circle(frame0[:, hw:])
    cx, cy, r = fit_r["cx"], fit_r["cy"], fit_r["r"]
    m = body_to_crop_for_profile(profile)
    t_s, q_w = body_attitudes(imu.time_s, imu.gyro, profile.axis_map,
                              sync_offset_ms=60.0)

    def seed_from_px(t, px, py):
        ox, oy = float(px) - cx, float(py) - cy
        rho = max(float(np.hypot(ox, oy)), 1e-9)
        inc = rho / r * _math.radians(90.300)
        s = _math.sin(inc) / rho
        d_prov = np.array([-ox * s, -oy * s, -_math.cos(inc)])
        d_world = body_dir_to_world_dir(m.T @ d_prov,
                                        sample_attitude(t_s, q_w, t))
        sy, sp = dir_to_yaw_pitch(d_world)
        return TrackSeed(t=float(t), world_yaw_deg=float(sy),
                         world_pitch_deg=float(sp), size_deg=20.0)

    def angle_deg(a, b):
        da = yaw_pitch_to_dir(a.yaw_deg, a.pitch_deg)
        db = yaw_pitch_to_dir(b.yaw_deg, b.pitch_deg)
        return float(np.degrees(np.arccos(np.clip(da @ db, -1, 1))))

    def overlap_p95(samples, ref_samples):
        errs = []
        refs = [(x.t, x) for x in ref_samples if not x.lost]
        for x in samples:
            if x.lost:
                continue
            near = min(refs, key=lambda tx: abs(tx[0] - x.t), default=None)
            if near is not None and abs(near[0] - x.t) <= 0.06:
                errs.append(angle_deg(x, near[1]))
        if not errs:
            return 0, None
        return len(errs), float(np.percentile(errs, 95))

    class _RecordingProvider:
        """Delegate that records every rendered crop by media t, for
        the pixel checks below."""

        def __init__(self, inner):
            self._inner = inner
            self.body_to_crop = inner.body_to_crop
            self.crops = {}

        def __getattr__(self, k):
            return getattr(self._inner, k)

        def crop(self, t, *args, **kwargs):
            c = self._inner.crop(t, *args, **kwargs)
            self.crops[round(float(t), 3)] = c.copy()
            return c

    def crop_at(rec, t):
        k = min(rec.crops, key=lambda kt: abs(kt - t))
        assert abs(k - t) <= 0.06, (t, k)
        return rec.crops[k]

    def orange_blob_area(crop):
        """Largest orange HSV blob area (px) in a crop: the child's
        helmet. Measured on this footage: 125 px at 510.04 s and
        176 px at 512.04 s (subject followed), <= 8 px in the held
        crops at 515.85/518.55/520.55 s (subject out of frame)."""
        if crop.ndim == 2:
            return 0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([8, 90, 90]),
                           np.array([28, 255, 255]))
        n, _lab, stats, _cent = cv2.connectedComponentsWithStats(
            mask, connectivity=8)
        if n <= 1:
            return 0
        return int(np.max(stats[1:, cv2.CC_STAT_AREA]))

    seed480 = seed_from_px(480.0, 112.0, 453.0)
    times = stride_sample_times(480.0, 570.0, fps, hz=10.0)
    with DualFisheyeVideoCrops(FILE006_LRV, t0=0.0, body_to_crop=m) as prov:
        prov.fps = fps
        rec = _RecordingProvider(prov)
        res = track_subject(rec, seed480, t_s, q_w, times,
                            coast_max_s=3.0)
    s = res.samples
    first_lost = next((x.t for x in s if x.lost), None)
    last_acc = max((x.t for x in s
                    if not x.lost and not x.coasted), default=None)
    print(f"\nX4 ski file006 coast: first lost {first_lost}, last accepted "
          f"{last_acc}, n_coasted={res.stats.n_coasted}, "
          f"coasted spans {coasted_spans(s)}")
    # Honest refusal: no coast episode opens on the untrusted
    # seam lock (anchor chain broken), the failure sample goes
    # lost, nothing relocks, and no measured lock on snow/seam
    # is reported past the seam.
    assert res.stats.n_coasted == 0
    assert coasted_spans(s) == []
    assert all(x.conf == COAST_CONF for x in s if x.coasted)
    assert first_lost is not None and 515.0 <= first_lost <= 516.0
    assert last_acc is not None and 515.0 <= last_acc < first_lost
    assert all(x.lost for x in s if x.t >= first_lost)

    # Pixel evidence: subject present and followed pre-drift;
    # absent from the held crops after the refusal.
    for probe in (510.04, 512.04):
        area = orange_blob_area(crop_at(rec, probe))
        print(f"X4 ski file006 coast: orange helmet area at {probe} s = "
              f"{area} px")
        assert area >= 80, (probe, area)
    for probe in (515.85, 518.55, 520.55):
        area = orange_blob_area(crop_at(rec, probe))
        print(f"X4 ski file006 coast: orange helmet area at held crop "
              f"{probe} s = {area} px")
        assert area < 20, (probe, area)

    # 30 Hz locked reference (seed 480, coast off). Real bound over
    # the non-empty pre-drift overlap; the coasted overlap is empty
    # by construction now (no coasted samples), so it is reported
    # only -- any assertion over it would be vacuous.
    times30 = stride_sample_times(480.0, 535.0, fps, hz=30.0)
    with DualFisheyeVideoCrops(FILE006_LRV, t0=0.0, body_to_crop=m) as prov:
        prov.fps = fps
        ref30 = track_subject(prov, seed480, t_s, q_w, times30)
    n_pre, p95_pre = overlap_p95(
        [x for x in s if not x.lost and x.t <= 512.35], ref30.samples)
    n_coast30, p95_coast30 = overlap_p95(
        [x for x in s if x.coasted], ref30.samples)
    print(f"X4 ski file006 coast: 30Hz pre-drift overlap n={n_pre} "
          f"p95={p95_pre}; coasted overlap n={n_coast30} "
          f"p95={p95_coast30} (30Hz locked to "
          f"{max((x.t for x in ref30.samples if not x.lost), default=None)})")
    assert n_pre > 100 and p95_pre is not None and p95_pre < 5.0
